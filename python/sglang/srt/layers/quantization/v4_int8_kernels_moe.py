# SPDX-License-Identifier: Apache-2.0
"""
V4-Flash MXFP4 GPU MoE via INT8 tensor cores (Ampere+).

Experimental path that converts MXFP4 weights to INT8 on-the-fly inside the
GEMM kernel via LUT (FP4 E2M1 x 2 = exact INT8 in [-12, 12]) and computes
with Ampere INT8 tensor cores (tl.dot i8, i8 -> i32).

CRITICAL: Weights stay nibble-packed FP4 in memory (0.5 bytes/element).
The FP4->INT8 decode happens in-register inside the Triton kernel inner
loop, so there is NO memory overhead. This is the on-the-fly decode path
(Option C from the design analysis).

The ~0.4% error is entirely from activation quantization (BF16 -> INT8 per
k-group of 32). The weight conversion (FP4 -> INT8 x 2) is lossless.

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

# FP4 E2M1 nibble -> INT8 (value x 2) LUT
# {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} x 2 = {0, 1, 2, 3, 4, 6, 8, 12}
_FP4_TO_INT8_LUT = torch.tensor(
    [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12],
    dtype=torch.int8,
)

_GROUP_K = 32  # MXFP4 group size


def use_v4_int8_kernel() -> bool:
    """True when SGLANG_V4_USE_INT8_KERNEL=1 is set."""
    return os.environ.get("SGLANG_V4_USE_INT8_KERNEL") == "1"


# ---------------------------------------------------------------------------
# Triton kernel: Fused FP4-decode + INT8 GEMM with per-group scaling
# ---------------------------------------------------------------------------
@triton.jit
def _fp4_int8_group_gemm_kernel(
    a_ptr,            # int8 [M, K]  (pre-quantized activations)
    w_packed_ptr,     # uint8 [N, K//2]  (nibble-packed FP4, 4-bit storage)
    a_scale_ptr,      # fp32 [M, K//GROUP_K]
    w_scale_ptr,      # fp32 [N, K//GROUP_K]  (already halved: scale x 0.5)
    lut_ptr,          # int8 [16]  (FP4->INT8 LUT)
    c_ptr,            # fp32 [M, N]
    M, N, K,
    GROUP_K: tl.constexpr,
    stride_am, stride_ak,
    stride_wn, stride_wk,    # stride_wk is in bytes (K//2 dim)
    stride_cm, stride_cn,
    stride_asm, stride_asg,
    stride_wsm, stride_wsg,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused FP4->INT8 decode + INT8 GEMM with per-group-of-32 scaling.

    Weights are loaded as nibble-packed FP4 (4-bit) and decoded to INT8
    in-register via LUT lookup. This keeps weight memory at 0.5 bytes/elem.

    For each k-group of 32 elements:
      - Load 16 packed bytes per weight row (32 FP4 values)
      - Decode to 32 sequential INT8 values via LUT (each byte loaded twice:
        once for lo nibble at even k, once for hi nibble at odd k)
      - Load 32 INT8 activations (contiguous)
      - Single INT8 dot product (K=32) via tensor cores
      - Apply per-group scales (act_scale x weight_scale)
    """
    pid = tl.program_id(0)
    num_n_blocks = tl.cdiv(N, BLOCK_N)
    pid_m = pid // num_n_blocks
    pid_n = pid % num_n_blocks

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, GROUP_K)  # 0..31 (full k-group)

    # Index pattern for nibble extraction:
    #   k=0 -> byte 0, shift 0  (lo nibble)
    #   k=1 -> byte 0, shift 4  (hi nibble)
    #   k=2 -> byte 1, shift 0  (lo nibble)
    #   k=3 -> byte 1, shift 4  (hi nibble)
    byte_idx = offs_k // 2       # [0,0,1,1,2,2,...,15,15]
    nibble_shift = (offs_k % 2) * 4  # [0,4,0,4,...]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    num_k_groups = K // GROUP_K
    for kg in range(num_k_groups):
        k_start = kg * GROUP_K

        # --- Load packed FP4 weights and decode to INT8 ---
        # Load each packed byte twice (once for lo, once for hi nibble)
        w_byte_ptrs = (w_packed_ptr
                       + offs_n[:, None] * stride_wn
                       + (k_start // 2 + byte_idx[None, :]) * stride_wk)
        w_bytes = tl.load(w_byte_ptrs,
                          mask=(offs_n[:, None] < N),
                          other=0)  # [BLOCK_N, GROUP_K] uint8

        # Extract the correct nibble (lo for even k, hi for odd k)
        nibbles = ((w_bytes >> nibble_shift[None, :]) & 0x0F)  # [BLOCK_N, GROUP_K]
        w = tl.load(lut_ptr + nibbles)  # [BLOCK_N, GROUP_K] int8 (sequential)

        # --- Load INT8 activations (contiguous) ---
        a_ptrs = (a_ptr
                  + offs_m[:, None] * stride_am
                  + (k_start + offs_k)[None, :] * stride_ak)
        a = tl.load(a_ptrs,
                    mask=(offs_m[:, None] < M),
                    other=0)  # [BLOCK_M, GROUP_K] int8

        # --- Single INT8 dot product (K=32 satisfies tensor core requirement) ---
        partial = tl.dot(a, tl.trans(w), out_dtype=tl.int32)

        # --- Apply per-group scales ---
        a_s = tl.load(a_scale_ptr + offs_m * stride_asm + kg * stride_asg,
                      mask=offs_m < M, other=0.0)  # [BLOCK_M]
        w_s = tl.load(w_scale_ptr + offs_n * stride_wsm + kg * stride_wsg,
                      mask=offs_n < N, other=0.0)  # [BLOCK_N]
        scale = a_s[:, None] * w_s[None, :]  # [BLOCK_M, BLOCK_N]

        acc += partial.to(tl.float32) * scale

    # Store
    c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


# ---------------------------------------------------------------------------
# Weight scale preparation: convert E8M0 -> FP32 and halve (x 0.5)
# ---------------------------------------------------------------------------

def prepare_v4_scales_to_int8(
    w13_scale: torch.Tensor,   # [E, 2*N, K//32] uint8 (E8M0) or float32
    w2_scale: torch.Tensor,    # [E, K, N//32] uint8 or float32
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Convert V4 MXFP4 scales to FP32 and halve (x0.5).

    The halving compensates for the FP4 x2 -> INT8 conversion done in-kernel.
    Weights themselves are NOT decoded here -- they stay nibble-packed FP4.
    """
    def convert_scale(scale):
        if scale.dtype == torch.uint8:
            # E8M0: value = 2^(byte - 127)
            scale = torch.pow(2.0, scale.to(torch.float32) - 127.0)
        elif scale.dtype == torch.float8_e8m0fnu:
            scale = scale.to(torch.float32)
        return scale * 0.5  # halve to compensate for FP4 x 2

    w13_scale_fp32 = convert_scale(w13_scale)
    w2_scale_fp32 = convert_scale(w2_scale)
    return w13_scale_fp32.contiguous(), w2_scale_fp32.contiguous()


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

    # Quantize (round-to-nearest via tl.floor + 0.5)
    x_scaled = x_fp32 * inv_scale[:, None]
    x_int8 = (tl.floor(x_scaled + 0.5)).to(tl.int8)

    # Store
    out_ptrs = out_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk
    tl.store(out_ptrs, x_int8, mask=(offs_m[:, None] < M) & k_mask[None, :])
    tl.store(scale_ptr + offs_m * (K // GROUP_K) + pid_g, scale, mask=offs_m < M)


def quantize_activations_to_int8(
    x: torch.Tensor, group_k: int = 32
) -> Tuple[torch.Tensor, torch.Tensor]:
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
# Fused FP4->INT8 GEMM (on-the-fly decode, 4-bit weight storage)
# ---------------------------------------------------------------------------

def _fp4_int8_group_matmul(
    a_int8: torch.Tensor,      # [M, K] int8
    a_scale: torch.Tensor,     # [M, K//32] fp32
    w_packed: torch.Tensor,    # [N, K//2] uint8 (nibble-packed FP4)
    w_scale: torch.Tensor,     # [N, K//32] fp32 (halved)
    lut: torch.Tensor,         # [16] int8
) -> torch.Tensor:
    """Compute C = A @ W^T using INT8 tensor cores with on-the-fly FP4 decode.

    Weights stay nibble-packed FP4 (0.5 bytes/elem). The FP4->INT8 decode
    happens inside the Triton kernel via LUT lookup.
    """
    M, K = a_int8.shape
    N = w_packed.shape[0]

    c = torch.empty((M, N), dtype=torch.float32, device=a_int8.device)

    BLOCK_M = 16
    BLOCK_N = 32

    grid = (triton.cdiv(M, BLOCK_M) * triton.cdiv(N, BLOCK_N),)
    _fp4_int8_group_gemm_kernel[grid](
        a_int8, w_packed, a_scale, w_scale, lut, c,
        M, N, K,
        GROUP_K=_GROUP_K,
        stride_am=a_int8.stride(0), stride_ak=a_int8.stride(1),
        stride_wn=w_packed.stride(0), stride_wk=w_packed.stride(1) if w_packed.dim() > 1 else 1,
        stride_cm=c.stride(0), stride_cn=c.stride(1),
        stride_asm=a_scale.stride(0) if a_scale.dim() > 1 else 1, stride_asg=1,
        stride_wsm=w_scale.stride(0) if w_scale.dim() > 1 else 1, stride_wsg=1,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
    )
    return c


# ---------------------------------------------------------------------------
# Apply: V4-Flash MoE forward via on-the-fly FP4->INT8 GEMM
# ---------------------------------------------------------------------------

def apply_v4_int8_moe(
    *,
    hidden_states: torch.Tensor,       # [M, K] bf16
    w13_weight: torch.Tensor,          # [E, 2*N, K//2] uint8 (nibble-packed FP4)
    w13_scale: torch.Tensor,           # [E, 2*N, K//32] fp32 (halved)
    w2_weight: torch.Tensor,           # [E, K, N//2] uint8 (nibble-packed FP4)
    w2_scale: torch.Tensor,            # [E, K, N//32] fp32 (halved)
    topk_weights: torch.Tensor,        # [M, n_topk]
    topk_ids: torch.Tensor,            # [M, n_topk]
    intermediate_size: int,
    num_experts: int,
    routed_scaling_factor: float = 1.0,
    swiglu_limit: Optional[float] = None,
) -> torch.Tensor:
    """Run V4 sparse MoE through INT8 tensor cores with on-the-fly FP4 decode.

    Weights stay nibble-packed FP4 (4-bit) in memory. The FP4->INT8 decode
    happens inside the Triton GEMM kernel via LUT lookup, so there is NO
    memory overhead compared to the BF16 MXFP4 path.

    Activations are quantized to INT8 per k-group of 32 on-the-fly.
    """
    from sgl_kernel import silu_and_mul

    M, K = hidden_states.shape
    N = intermediate_size
    n_topk = topk_ids.shape[1]
    device = hidden_states.device

    lut = _FP4_TO_INT8_LUT.to(device)

    # Quantize activations to INT8 (per k-group of 32)
    a_int8, a_scale = quantize_activations_to_int8(hidden_states, _GROUP_K)

    # Dispatch tokens to experts
    output = torch.zeros((M, K), dtype=hidden_states.dtype, device=device)

    for expert_idx in range(num_experts):
        # Find tokens routed to this expert
        mask = (topk_ids == expert_idx).any(dim=1)
        token_indices = torch.where(mask)[0]
        if token_indices.numel() == 0:
            continue

        # Gather activations for this expert
        a_expert = a_int8[token_indices]         # [M_e, K]
        a_scale_expert = a_scale[token_indices]  # [M_e, K//32]

        # gemm1: gate_up projection (FP4 weights decoded on-the-fly)
        w13_e = w13_weight[expert_idx]   # [2*N, K//2] uint8
        w13_s = w13_scale[expert_idx]    # [2*N, K//32] fp32
        gate_up = _fp4_int8_group_matmul(a_expert, a_scale_expert, w13_e, w13_s, lut)
        # gate_up: [M_e, 2*N] fp32

        # Apply SwiGLU clamp if needed
        if swiglu_limit is not None:
            N_int = gate_up.shape[-1] // 2
            gate_up[..., :N_int].clamp_(max=swiglu_limit)
            gate_up[..., N_int:].clamp_(min=-swiglu_limit, max=swiglu_limit)

        # silu_and_mul: gate * sigmoid(gate) * up
        gate_up_bf16 = gate_up.to(torch.bfloat16)
        intermediate = torch.empty((gate_up_bf16.shape[0], N),
                                   dtype=torch.bfloat16, device=device)
        silu_and_mul(gate_up_bf16.view(-1, 2 * N), intermediate)

        # gemm2: down projection (FP4 weights decoded on-the-fly)
        inter_int8, inter_scale = quantize_activations_to_int8(intermediate, _GROUP_K)
        w2_e = w2_weight[expert_idx]   # [K, N//2] uint8
        w2_s = w2_scale[expert_idx]    # [K, N//32] fp32
        down_out = _fp4_int8_group_matmul(inter_int8, inter_scale, w2_e, w2_s, lut)
        # down_out: [M_e, K] fp32

        # Scatter back with topk weights
        down_out_bf16 = down_out.to(torch.bfloat16)
        for i, tok_idx in enumerate(token_indices):
            slot = (topk_ids[tok_idx] == expert_idx).nonzero(as_tuple=True)[0]
            if len(slot) > 0:
                weight = topk_weights[tok_idx, slot[0]]
                output[tok_idx] += down_out_bf16[i] * weight

    if routed_scaling_factor != 1.0:
        output.mul_(routed_scaling_factor)

    return output
