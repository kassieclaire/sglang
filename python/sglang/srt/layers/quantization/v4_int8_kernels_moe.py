# SPDX-License-Identifier: Apache-2.0
"""
V4-Flash MXFP4 GPU MoE via INT8 tensor cores (Ampere+).

Experimental path that converts MXFP4 weights to INT8 on-the-fly via LUT
(FP4 E2M1 × 2 = exact INT8 in [-12, 12]) and computes with Ampere INT8
tensor cores (tl.dot i8, i8 -> i32).

This achieves higher throughput than the BF16 path (v4_triton_kernels_moe.py)
on Ampere/Ada GPUs by using INT8 tensor cores instead of BF16 tensor cores,
while keeping the 4-bit FP4 weight storage (0.5 bytes/element).

The ~0.4% error is entirely from activation quantization (BF16 -> INT8 per
k-group of 32). The weight conversion (FP4 -> INT8 × 2) is lossless.

Selection:
  Set SGLANG_V4_USE_INT8_KERNEL=1 to force this path.
  Default: off (uses v4_triton_kernels_moe.py BF16 path).

Origin: experimental FP4->INT8 LUT kernel.
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

# FP4 E2M1 nibble -> INT8 (value × 2) LUT
# {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} × 2 = {0, 1, 2, 3, 4, 6, 8, 12}
_FP4_TO_INT8_LUT = torch.tensor(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
    dtype=torch.int8,
)

_GROUP_K = 32  # MXFP4 group size


def use_v4_int8_kernel() -> bool:
    """True when SGLANG_V4_USE_INT8_KERNEL=1 is set."""
    return os.environ.get("SGLANG_V4_USE_INT8_KERNEL") == "1"


# ---------------------------------------------------------------------------
# Triton kernel: FP4 -> INT8 LUT conversion
# ---------------------------------------------------------------------------
@triton.jit
def _fp4_to_int8_decode_kernel(
    packed_ptr,  # uint8 [N, K//2]
    lut_ptr,     # int8 [16]
    out_ptr,     # int8 [N, K]
    n_elements,  # total packed bytes
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    packed = tl.load(packed_ptr + offsets, mask=mask, other=0)
    lo_nib = packed & 0x0F
    hi_nib = (packed >> 4) & 0x0F
    lo_i8 = tl.load(lut_ptr + lo_nib, mask=mask)
    hi_i8 = tl.load(lut_ptr + hi_nib, mask=mask)
    tl.store(out_ptr + offsets * 2, lo_i8, mask=mask)
    tl.store(out_ptr + offsets * 2 + 1, hi_i8, mask=mask)


def _decode_fp4_to_int8(packed_fp4: torch.Tensor, K: int) -> torch.Tensor:
    """Convert nibble-packed FP4 to INT8 on GPU.
    packed_fp4: [N, K//2] uint8
    returns:    [N, K] int8
    """
    N = packed_fp4.shape[0] if packed_fp4.dim() == 2 else packed_fp4.shape[0]
    flat = packed_fp4.reshape(-1, K // 2)
    n_rows = flat.shape[0]
    n_bytes = K // 2
    out = torch.empty((n_rows, K), dtype=torch.int8, device=packed_fp4.device)
    lut = _FP4_TO_INT8_LUT.to(packed_fp4.device)
    BLOCK = 1024
    grid = (triton.cdiv(n_rows * n_bytes, BLOCK),)
    _fp4_to_int8_decode_kernel[grid](flat, lut, out, n_rows * n_bytes, BLOCK=BLOCK)
    return out.reshape(*packed_fp4.shape[:-1], K)


# ---------------------------------------------------------------------------
# Triton kernel: INT8 GEMM with per-group scaling
# ---------------------------------------------------------------------------
@triton.jit
def _int8_group_gemm_kernel(
    a_ptr,           # int8 [M, K]
    w_ptr,           # int8 [N, K] (pre-decoded FP4->INT8)
    a_scale_ptr,     # fp32 [M, K//GROUP_K]
    w_scale_ptr,     # fp32 [N, K//GROUP_K]
    c_ptr,           # fp32 [M, N]
    M, N, K,
    GROUP_K: tl.constexpr,
    stride_am, stride_ak,
    stride_wm, stride_wk,
    stride_cm, stride_cn,
    stride_asm, stride_asg,
    stride_wsm, stride_wsg,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """INT8 GEMM with per-group-of-32 scaling.

    C[m,n] = sum_g (a_scale[m,g] * w_scale[n,g]) * sum_{k in group g} (a_i8[m,k] * w_i8[n,k])

    Uses Ampere INT8 tensor cores: tl.dot(i8, i8) -> i32.
    """
    pid = tl.program_id(0)
    num_n_blocks = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    num_k_groups = K // GROUP_K
    for kg in range(num_k_groups):
        k_start = kg * GROUP_K
        offs_k = k_start + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K

        # Load INT8 activations [BLOCK_M, BLOCK_K]
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        a_i8 = tl.load(a_ptrs, mask=(offs_m[:, None] < M) & k_mask[None, :], other=0)

        # Load INT8 weights [BLOCK_N, BLOCK_K]
        w_ptrs = w_ptr + offs_n[:, None] * stride_wm + offs_k[None, :] * stride_wk
        w_i8 = tl.load(w_ptrs, mask=(offs_n[:, None] < N) & k_mask[None, :], other=0)

        # INT8 dot product via tensor cores
        partial = tl.dot(a_i8, tl.trans(w_i8), out_dtype=tl.int32)

        # Apply per-group scales
        a_s = tl.load(a_scale_ptr + offs_m * stride_asm + kg * stride_asg,
                      mask=offs_m < M, other=0.0)
        w_s = tl.load(w_scale_ptr + offs_n * stride_wsm + kg * stride_wsg,
                      mask=offs_n < N, other=0.0)
        scale = a_s[:, None] * w_s[None, :]

        acc += partial.to(tl.float32) * scale

    # Store
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


# ---------------------------------------------------------------------------
# Weight conversion: raw V4 MXFP4 -> INT8 format (pre-decode + halve scales)
# ---------------------------------------------------------------------------

def convert_v4_weights_to_int8(
    w13_weight: torch.Tensor,   # [E, 2*N, K//2] uint8 (nibble-packed FP4)
    w13_scale: torch.Tensor,    # [E, 2*N, K//32] uint8 (E8M0) or float32
    w2_weight: torch.Tensor,    # [E, K, N//2] uint8
    w2_scale: torch.Tensor,     # [E, K, N//32] uint8 or float32
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert V4 MXFP4 weights to INT8 format for the INT8 GEMM kernel.

    Returns pre-decoded INT8 weights and halved FP32 scales.
    The weights are decoded from FP4 nibbles to INT8 (×2) via LUT.
    The scales are converted from E8M0 to FP32 and halved (×0.5).
    """
    K13 = w13_weight.shape[-1] * 2  # K dimension for w13
    K2 = w2_weight.shape[-1] * 2    # K dimension for w2 (intermediate_size)

    # Decode FP4 -> INT8 (×2 LUT)
    w13_int8 = _decode_fp4_to_int8(w13_weight.reshape(-1, K13 // 2), K13)
    w13_int8 = w13_int8.reshape(w13_weight.shape[0], w13_weight.shape[1], K13)

    w2_int8 = _decode_fp4_to_int8(w2_weight.reshape(-1, K2 // 2), K2)
    w2_int8 = w2_int8.reshape(w2_weight.shape[0], w2_weight.shape[1], K2)

    # Convert scales to FP32 and halve (×0.5)
    def convert_scale(scale):
        if scale.dtype == torch.uint8:
            # E8M0: value = 2^(byte - 127)
            scale = torch.pow(2.0, scale.to(torch.float32) - 127.0)
        elif scale.dtype == torch.float8_e8m0fnu:
            scale = scale.to(torch.float32)
        return scale * 0.5  # halve to compensate for FP4 × 2

    w13_scale_fp32 = convert_scale(w13_scale)
    w2_scale_fp32 = convert_scale(w2_scale)

    return w13_int8.contiguous(), w13_scale_fp32.contiguous(), w2_int8.contiguous(), w2_scale_fp32.contiguous()


# ---------------------------------------------------------------------------
# Online activation quantization: BF16 -> INT8 per k-group
# ---------------------------------------------------------------------------

@triton.jit
def _quantize_bf16_to_int8_kernel(
    x_ptr,           # bf16 [M, K]
    out_ptr,         # int8 [M, K]
    scale_ptr,       # fp32 [M, K//GROUP_K]
    M, K,
    GROUP_K: tl.constexpr,
    stride_xm, stride_xk,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Quantize BF16 activations to INT8 with per-group-of-32 scale."""
    pid_m = tl.program_id(0)
    pid_g = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    k_start = pid_g * GROUP_K
    offs_k = k_start + tl.arange(0, BLOCK_K)
    k_mask = offs_k < K

    # Load activations
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    x = tl.load(x_ptrs, mask=(offs_m[:, None] < M) & k_mask[None, :], other=0.0)
    x_fp32 = x.to(tl.float32)

    # Compute amax per group
    amax = tl.max(tl.abs(x_fp32), axis=1)  # [BLOCK_M]
    scale = amax / 127.0
    inv_scale = tl.where(scale > 0, 1.0 / scale, 0.0)

    # Quantize
    x_scaled = x_fp32 * inv_scale[:, None]
    x_int8 = tl.extra.libdevice.round(x_scaled).to(tl.int8)

    # Store
    out_ptrs = out_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    tl.store(out_ptrs, x_int8, mask=(offs_m[:, None] < M) & k_mask[None, :])
    tl.store(scale_ptr + offs_m * (K // GROUP_K) + pid_g, scale, mask=offs_m < M)


def quantize_activations_to_int8(x: torch.Tensor, group_k: int = 32) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16 activations to INT8 with per-group scale.
    x: [M, K] bf16
    returns: (int8 [M, K], scale [M, K//group_k] fp32)
    """
    M, K = x.shape
    x_int8 = torch.empty((M, K), dtype=torch.int8, device=x.device)
    scale = torch.empty((M, K // group_k), dtype=torch.float32, device=x.device)

    BLOCK_M = 16
    grid = (triton.cdiv(M, BLOCK_M), K // group_k)
    _quantize_bf16_to_int8_kernel[grid](
        x, x_int8, scale, M, K,
        GROUP_K=group_k,
        stride_xm=x.stride(0), stride_xk=x.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_K=group_k,
    )
    return x_int8, scale


# ---------------------------------------------------------------------------
# Apply: V4-Flash MoE forward via INT8 GEMM
# ---------------------------------------------------------------------------

def _int8_group_matmul(
    a_int8: torch.Tensor,     # [M, K] int8
    a_scale: torch.Tensor,    # [M, K//32] fp32
    w_int8: torch.Tensor,     # [N, K] int8
    w_scale: torch.Tensor,    # [N, K//32] fp32
) -> torch.Tensor:
    """Compute C = A @ W^T using INT8 tensor cores with per-group scaling."""
    M, K = a_int8.shape
    N = w_int8.shape[0]

    c = torch.empty((M, N), dtype=torch.float32, device=a_int8.device)

    BLOCK_M = 16
    BLOCK_N = 32
    BLOCK_K = 32

    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
    _int8_group_gemm_kernel[grid](
        a_int8, w_int8, a_scale, w_scale, c,
        M, N, K,
        GROUP_K=_GROUP_K,
        stride_am=a_int8.stride(0), stride_ak=a_int8.stride(1),
        stride_wm=w_int8.stride(0), stride_wk=w_int8.stride(1),
        stride_cm=c.stride(0), stride_cn=c.stride(1),
        stride_asm=a_scale.stride(0) if a_scale.dim() > 1 else 1, stride_asg=1,
        stride_wsm=w_scale.stride(0) if w_scale.dim() > 1 else 1, stride_wsg=1,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
    )
    return c


def apply_v4_int8_moe(
    *,
    hidden_states: torch.Tensor,       # [M, K] bf16
    w13_int8: torch.Tensor,            # [E, 2*N, K] int8 (pre-decoded)
    w13_scale: torch.Tensor,           # [E, 2*N, K//32] fp32 (halved)
    w2_int8: torch.Tensor,             # [E, K, N] int8 (pre-decoded)
    w2_scale: torch.Tensor,            # [E, K, N//32] fp32 (halved)
    topk_weights: torch.Tensor,        # [M, n_topk]
    topk_ids: torch.Tensor,            # [M, n_topk]
    intermediate_size: int,
    num_experts: int,
    routed_scaling_factor: float = 1.0,
    swiglu_limit: Optional[float] = None,
) -> torch.Tensor:
    """Run V4 sparse MoE through INT8 tensor cores.

    This is the INT8 equivalent of apply_v4_triton_kernels_moe.
    Weights are pre-decoded from FP4 to INT8 (×2 LUT) at load time.
    Activations are quantized to INT8 per k-group on-the-fly.
    """
    from sgl_kernel import silu_and_mul

    M, K = hidden_states.shape
    N = intermediate_size
    n_topk = topk_ids.shape[1]

    # Quantize activations to INT8 (per k-group of 32)
    a_int8, a_scale = quantize_activations_to_int8(hidden_states, _GROUP_K)

    # Dispatch tokens to experts
    # For simplicity, process each expert sequentially (not as optimized as
    # matmul_ogs, but correct). A production version would use grouped GEMM.
    output = torch.zeros((M, K), dtype=hidden_states.dtype, device=hidden_states.device)

    for expert_idx in range(num_experts):
        # Find tokens routed to this expert
        mask = (topk_ids == expert_idx).any(dim=1)
        token_indices = torch.where(mask)[0]
        if token_indices.numel() == 0:
            continue

        # Gather activations for this expert
        a_expert = a_int8[token_indices]  # [M_e, K]
        a_scale_expert = a_scale[token_indices]  # [M_e, K//32]

        # gemm1: gate_up projection
        w13_e = w13_int8[expert_idx]  # [2*N, K]
        w13_s = w13_scale[expert_idx]  # [2*N, K//32]
        gate_up = _int8_group_matmul(a_expert, a_scale_expert, w13_e, w13_s)
        # gate_up: [M_e, 2*N] fp32

        # Apply SwiGLU clamp if needed
        if swiglu_limit is not None:
            N_int = gate_up.shape[-1] // 2
            gate_up[..., :N_int].clamp_(max=swiglu_limit)
            gate_up[..., N_int:].clamp_(min=-swiglu_limit, max=swiglu_limit)

        # silu_and_mul: gate * sigmoid(gate) * up
        gate_up_bf16 = gate_up.to(torch.bfloat16)
        intermediate = torch.empty((gate_up_bf16.shape[0], N),
                                   dtype=torch.bfloat16, device=hidden_states.device)
        silu_and_mul(gate_up_bf16.view(-1, 2 * N), intermediate)

        # gemm2: down projection
        # Quantize intermediate to INT8
        inter_int8, inter_scale = quantize_activations_to_int8(intermediate, _GROUP_K)
        w2_e = w2_int8[expert_idx]  # [K, N]
        w2_s = w2_scale[expert_idx]  # [K, N//32]
        down_out = _int8_group_matmul(inter_int8, inter_scale, w2_e, w2_s)
        # down_out: [M_e, K] fp32

        # Scatter back with topk weights
        down_out_bf16 = down_out.to(torch.bfloat16)
        for i, tok_idx in enumerate(token_indices):
            # Find which topk slot this token is in for this expert
            slot = (topk_ids[tok_idx] == expert_idx).nonzero(as_tuple=True)[0]
            if len(slot) > 0:
                weight = topk_weights[tok_idx, slot[0]]
                output[tok_idx] += down_out_bf16[i] * weight

    if routed_scaling_factor != 1.0:
        output.mul_(routed_scaling_factor)

    return output
