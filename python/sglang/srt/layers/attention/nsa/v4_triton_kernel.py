# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Ported from vllm-project/vllm PR #40929 (head: bbbearxyz/vllm@10934adf,
# vllm/model_executor/layers/deepseek_v4_triton_kernels.py).
# Provides a portable Triton implementation of DeepSeek V4 sparse FP8
# MLA decode for hardware where the standalone flash_mla CUDA kernel is
# unavailable (notably SM_120 / RTX 5090).
"""Triton fallback for DeepSeek V4 sparse FP8 MLA decode."""

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634

DEEPSEEK_V4_MLA_HEAD_DIM = 512
FP8_DS_MLA_FP8_DIM = 448
FP8_DS_MLA_SCALE_GROUP = 64
FP8_DS_MLA_SCALE_BYTES = 8
FP8_DS_MLA_TOKEN_BYTES = 576

# Ampere (SM_80/SM_86/SM_87) fallback: Triton cannot load fp8e4nv (E4M3)
# pointers on these architectures, so the _decode_sparse_attention_fp8_kernel
# fails at JIT time. On Ampere we use the pure-PyTorch decode_sparse_attention_torch.
_USE_TRITON_KERNEL = True
if torch.cuda.is_available():
    _major, _minor = torch.cuda.get_device_capability(0)
    if _major < 8 or (_major == 8 and _minor < 9):
        _USE_TRITON_KERNEL = False


@triton.jit
def _decode_sparse_attention_fp8_kernel(
    q_ptr,
    swa_cache_fp8_ptr,
    swa_cache_bf16_ptr,
    swa_cache_u8_ptr,
    swa_indices_ptr,
    swa_lens_ptr,
    extra_cache_fp8_ptr,
    extra_cache_bf16_ptr,
    extra_cache_u8_ptr,
    extra_indices_ptr,
    extra_lens_ptr,
    sink_ptr,
    out_ptr,
    num_tokens: tl.constexpr,
    num_heads: tl.constexpr,
    swa_index_topk: tl.constexpr,
    extra_index_topk: tl.constexpr,
    swa_num_blocks: tl.constexpr,
    extra_num_blocks: tl.constexpr,
    swa_block_size: tl.constexpr,
    extra_block_size: tl.constexpr,
    swa_stride_block_bytes: tl.constexpr,
    extra_stride_block_bytes: tl.constexpr,
    sm_scale_log2: tl.constexpr,
    stride_qt: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qd: tl.constexpr,
    stride_swa_indices_t: tl.constexpr,
    stride_swa_indices_k: tl.constexpr,
    stride_extra_indices_t: tl.constexpr,
    stride_extra_indices_k: tl.constexpr,
    stride_out_t: tl.constexpr,
    stride_out_h: tl.constexpr,
    stride_out_d: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
    FP8_DIM: tl.constexpr,
    SCALE_GROUP: tl.constexpr,
    SCALE_BYTES: tl.constexpr,
    TOKEN_BYTES: tl.constexpr,
    HAS_EXTRA: tl.constexpr,
    HAS_SINK: tl.constexpr,
    LOG2E_CONST: tl.constexpr,
):
    token_id = tl.program_id(0)
    head_block = tl.program_id(1)
    heads = head_block * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_d = tl.arange(0, BLOCK_D)
    mask_h = heads < num_heads

    q = tl.load(
        q_ptr
        + token_id * stride_qt
        + heads[:, None] * stride_qh
        + offs_d[None, :] * stride_qd,
        mask=mask_h[:, None],
        other=0.0,
    )

    if HAS_SINK:
        sink = tl.load(sink_ptr + heads, mask=mask_h, other=-float("inf"))
        e_max = sink * LOG2E_CONST
        e_sum = tl.where(mask_h, 1.0, 0.0)
    else:
        e_max = tl.full((BLOCK_H,), -float("inf"), dtype=tl.float32)
        e_sum = tl.zeros((BLOCK_H,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)

    swa_len = tl.load(swa_lens_ptr + token_id)
    extra_len = tl.load(extra_lens_ptr + token_id) if HAS_EXTRA else 0
    total_len = extra_len + swa_len

    # Loop only over the actual KV positions, not the allocated tensor shape:
    # extra_index_topk + swa_index_topk reflects the page-table preallocation
    # for the full max_position_embeddings (e.g. ~8192 BLOCK_N tiles for V4
    # odd layers at compress_ratio=128 with 1M context), while total_len is
    # the actual per-token KV length (often a few tiles). In-loop masks
    # already zero out invalid lanes, so output is unaffected, but every
    # extra iteration still loads HBM and dispatches QK / softmax / V matmuls.
    loop_end = tl.cdiv(total_len, BLOCK_N) * BLOCK_N
    for start in range(0, loop_end, BLOCK_N):
        offs_n = start + tl.arange(0, BLOCK_N)
        use_extra = HAS_EXTRA & (offs_n < extra_len)
        use_swa = (offs_n >= extra_len) & (offs_n < total_len)

        extra_cols = offs_n
        swa_cols = offs_n - extra_len
        extra_idx = tl.load(
            extra_indices_ptr
            + token_id * stride_extra_indices_t
            + extra_cols * stride_extra_indices_k,
            mask=HAS_EXTRA & (extra_cols < extra_index_topk),
            other=-1,
        )
        swa_idx = tl.load(
            swa_indices_ptr
            + token_id * stride_swa_indices_t
            + swa_cols * stride_swa_indices_k,
            mask=(swa_cols >= 0) & (swa_cols < swa_index_topk),
            other=-1,
        )
        idx = tl.where(use_extra, extra_idx, swa_idx)

        extra_block = idx // extra_block_size
        extra_pos = idx - extra_block * extra_block_size
        swa_block = idx // swa_block_size
        swa_pos = idx - swa_block * swa_block_size
        valid_extra = use_extra & (idx >= 0) & (extra_block < extra_num_blocks)
        valid_swa = use_swa & (idx >= 0) & (swa_block < swa_num_blocks)
        valid = valid_extra | valid_swa

        extra_token_base = extra_block * extra_stride_block_bytes
        extra_token_base += extra_pos * TOKEN_BYTES
        swa_token_base = swa_block * swa_stride_block_bytes
        swa_token_base += swa_pos * TOKEN_BYTES
        token_base = tl.where(use_extra, extra_token_base, swa_token_base)
        block_size = tl.where(use_extra, extra_block_size, swa_block_size)
        stride_block_bytes = tl.where(
            use_extra, extra_stride_block_bytes, swa_stride_block_bytes
        )
        pos = tl.where(use_extra, extra_pos, swa_pos)

        is_fp8 = offs_d < FP8_DIM
        scale_offsets = (
            tl.where(use_extra, extra_block, swa_block)[:, None]
            * stride_block_bytes[:, None]
            + block_size[:, None] * TOKEN_BYTES
            + pos[:, None] * SCALE_BYTES
            + (offs_d[None, :] // SCALE_GROUP)
        )
        encoded_scale = tl.load(
            tl.where(use_extra[:, None], extra_cache_u8_ptr, swa_cache_u8_ptr)
            + scale_offsets,
            mask=valid[:, None] & is_fp8[None, :],
            other=127,
        ).to(tl.float32)
        fp8_scale = tl.exp2(encoded_scale - 127.0)

        fp8_offsets = token_base[:, None] + offs_d[None, :]
        fp8_vals = (
            tl.load(
                tl.where(use_extra[:, None], extra_cache_fp8_ptr, swa_cache_fp8_ptr)
                + fp8_offsets,
                mask=valid[:, None] & is_fp8[None, :],
                other=0.0,
            ).to(tl.float32)
            * fp8_scale
        )

        bf16_offsets = (token_base[:, None] + FP8_DIM) // 2
        bf16_offsets += offs_d[None, :] - FP8_DIM
        bf16_vals = tl.load(
            tl.where(use_extra[:, None], extra_cache_bf16_ptr, swa_cache_bf16_ptr)
            + bf16_offsets,
            mask=valid[:, None] & (~is_fp8[None, :]),
            other=0.0,
        ).to(tl.float32)
        k = tl.where(is_fp8[None, :], fp8_vals, bf16_vals)

        qk = tl.dot(q, tl.trans(k.to(q.dtype))) * sm_scale_log2
        qk = tl.where(
            mask_h[:, None] & valid[None, :],
            qk,
            -3.4028234663852886e38,
        )

        n_e_max = tl.maximum(tl.max(qk, 1), e_max)
        re_scale = tl.exp2(e_max - n_e_max)
        p = tl.exp2(qk - n_e_max[:, None])
        p = tl.where(mask_h[:, None] & valid[None, :], p, 0.0)
        acc = acc * re_scale[:, None] + tl.dot(p.to(k.dtype), k)
        e_sum = e_sum * re_scale + tl.sum(p, 1)
        e_max = n_e_max

    acc = acc / tl.maximum(e_sum, 1.0e-20)[:, None]
    tl.store(
        out_ptr
        + token_id * stride_out_t
        + heads[:, None] * stride_out_h
        + offs_d[None, :] * stride_out_d,
        acc.to(tl.bfloat16),
        mask=mask_h[:, None],
    )


def decode_sparse_attention_triton(
    q: torch.Tensor,
    swa_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lens: torch.Tensor,
    scale: float,
    attn_sink: torch.Tensor | None,
    out: torch.Tensor,
    extra_cache: torch.Tensor | None = None,
    extra_indices: torch.Tensor | None = None,
    extra_lens: torch.Tensor | None = None,
) -> None:
    """Run V4 sparse FP8 MLA decode through a portable Triton kernel.

    The kernel expects:
      q          : (N_tokens, num_heads, 512) bf16
      swa_cache  : (num_blocks, swa_block_size, head_bytes) uint8 packed
                   layout = [block_size * 576 data] + [block_size * 8 scale]
      swa_indices: (N_tokens, topk_swa) int32 (gets squeezed if 3D)
      swa_lens   : (N_tokens,) int32
      out        : (N_tokens, num_heads, 512) bf16, written in place
    """
    # Ampere fallback: Triton cannot load fp8e4nv pointers on SM < 8.9.
    if not _USE_TRITON_KERNEL:
        decode_sparse_attention_torch(
            q, swa_cache, swa_indices, swa_lens, scale,
            attn_sink, out, extra_cache, extra_indices, extra_lens,
        )
        return

    if swa_indices.ndim == 3:
        swa_indices = swa_indices.squeeze(1)
    if extra_indices is not None and extra_indices.ndim == 3:
        extra_indices = extra_indices.squeeze(1)

    num_tokens, num_heads, head_dim = q.shape
    if num_tokens == 0:
        return
    if head_dim != DEEPSEEK_V4_MLA_HEAD_DIM:
        raise ValueError(
            "DeepSeek V4 decode Triton fallback expects "
            f"D={DEEPSEEK_V4_MLA_HEAD_DIM}, got {head_dim}"
        )
    has_extra = (
        extra_cache is not None
        and extra_indices is not None
        and extra_lens is not None
    )
    if not has_extra:
        extra_cache = swa_cache
        extra_indices = swa_indices[:, :1]
        extra_lens = swa_lens

    assert extra_cache is not None
    assert extra_indices is not None
    assert extra_lens is not None
    grid = (num_tokens, triton.cdiv(num_heads, 8))
    _decode_sparse_attention_fp8_kernel[grid](
        q,
        swa_cache.view(torch.float8_e4m3fn),
        swa_cache.view(torch.bfloat16),
        swa_cache,
        swa_indices,
        swa_lens,
        extra_cache.view(torch.float8_e4m3fn),
        extra_cache.view(torch.bfloat16),
        extra_cache,
        extra_indices,
        extra_lens,
        attn_sink if attn_sink is not None else q,
        out,
        num_tokens,
        num_heads,
        swa_indices.shape[-1],
        extra_indices.shape[-1] if has_extra else 0,
        swa_cache.shape[0],
        extra_cache.shape[0],
        swa_cache.shape[1],
        extra_cache.shape[1],
        swa_cache.stride(0),
        extra_cache.stride(0),
        scale * LOG2E,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        swa_indices.stride(0),
        swa_indices.stride(1),
        extra_indices.stride(0),
        extra_indices.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        BLOCK_H=8,
        BLOCK_N=16,
        BLOCK_D=DEEPSEEK_V4_MLA_HEAD_DIM,
        FP8_DIM=FP8_DS_MLA_FP8_DIM,
        SCALE_GROUP=FP8_DS_MLA_SCALE_GROUP,
        SCALE_BYTES=FP8_DS_MLA_SCALE_BYTES,
        TOKEN_BYTES=FP8_DS_MLA_TOKEN_BYTES,
        HAS_EXTRA=has_extra,
        HAS_SINK=attn_sink is not None,
        LOG2E_CONST=LOG2E,
        num_warps=8,
    )


@torch.no_grad()
def decode_sparse_attention_torch(
    q: torch.Tensor,
    swa_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_lens: torch.Tensor,
    scale: float,
    attn_sink: torch.Tensor | None,
    out: torch.Tensor,
    extra_cache: torch.Tensor | None = None,
    extra_indices: torch.Tensor | None = None,
    extra_lens: torch.Tensor | None = None,
) -> None:
    """Pure-PyTorch V4 sparse FP8 MLA decode (Ampere fallback).

    Mirrors _decode_sparse_attention_fp8_kernel: loads the packed uint8 KV
    cache, dequantizes the FP8 nope part (448 dims, UE8M0 per-64-group scale)
    and BF16 rope part (64 dims), then runs standard softmax attention with
    the sparse (top-k) index selection. Processes one token at a time.
    """
    if swa_indices.ndim == 3:
        swa_indices = swa_indices.squeeze(1)
    if extra_indices is not None and extra_indices.ndim == 3:
        extra_indices = extra_indices.squeeze(1)

    num_tokens, num_heads, head_dim = q.shape
    if num_tokens == 0:
        return

    has_extra = (
        extra_cache is not None
        and extra_indices is not None
        and extra_lens is not None
    )
    if not has_extra:
        extra_cache = swa_cache
        extra_indices = swa_indices[:, :1]
        extra_lens = swa_lens

    device = q.device
    fp8_dim = FP8_DS_MLA_FP8_DIM  # 448
    rope_dim = head_dim - fp8_dim  # 64
    scale_group = FP8_DS_MLA_SCALE_GROUP  # 64
    num_scale_groups = fp8_dim // scale_group  # 7

    sm_scale_log2 = scale * LOG2E

    # pre-compute fp8 / bf16 / u8 views of the caches
    swa_u8 = swa_cache if swa_cache.dtype == torch.uint8 else swa_cache.view(torch.uint8)
    # IMPORTANT: swa_cache is a 3D view [num_pages, swa_window, k_cache_total_dim]
    # of the underlying 2D buffer [num_pages, bytes_per_page_padded]. The 3D view's
    # stride(0) = bytes_per_page_padded (149760), which includes 256 bytes of padding
    # per page. When we reshape(-1) to flatten, PyTorch creates a COPY that EXCLUDES
    # the padding (since the tensor is non-contiguous w.r.t. the 3D shape). So the
    # flattened copy has stride = swa_window * k_cache_total_dim = 256*584 = 149504
    # (no padding). We must use this unpadded stride for all offset computations.
    swa_unpadded_stride = swa_cache.shape[1] * swa_cache.shape[2]
    swa_fp8_flat = swa_u8.view(torch.float8_e4m3fn).reshape(-1)
    swa_bf16_flat = swa_u8.view(torch.bfloat16).reshape(-1)
    swa_u8_flat = swa_u8.reshape(-1)
    swa_block_size = swa_cache.shape[1]
    swa_stride_block_bytes = swa_unpadded_stride  # 256*584 = 149504 (no padding in flattened copy)

    if has_extra:
        extra_u8 = (
            extra_cache
            if extra_cache.dtype == torch.uint8
            else extra_cache.view(torch.uint8)
        )
        extra_fp8_flat = extra_u8.view(torch.float8_e4m3fn).reshape(-1)
        extra_bf16_flat = extra_u8.view(torch.bfloat16).reshape(-1)
        extra_u8_flat = extra_u8.reshape(-1)
        extra_block_size = extra_cache.shape[1]
        extra_stride_block_bytes = extra_block_size * extra_cache.shape[2]
    else:
        # defaults (never used since use_extra is all-False, but needed for torch.where)
        extra_fp8_flat = swa_fp8_flat
        extra_bf16_flat = swa_bf16_flat
        extra_u8_flat = swa_u8_flat
        extra_block_size = swa_block_size
        extra_stride_block_bytes = swa_stride_block_bytes

    # pre-build arange tensors
    arange_fp8 = torch.arange(fp8_dim, device=device)
    arange_rope = torch.arange(rope_dim, device=device)
    arange_groups = torch.arange(num_scale_groups, device=device)

    for t in range(num_tokens):
        swa_len_t = int(swa_lens[t].item())
        extra_len_t = int(extra_lens[t].item()) if has_extra else 0
        total_len_t = extra_len_t + swa_len_t
        if total_len_t == 0:
            out[t] = 0
            continue

        q_t = q[t].to(torch.float32)  # [num_heads, 512]

        # gather block/pos for extra and swa tokens
        if extra_len_t > 0:
            e_idx = extra_indices[t, :extra_len_t]
            e_block = e_idx // extra_block_size
            e_pos = e_idx - e_block * extra_block_size
            e_token_base = (
                e_block * extra_stride_block_bytes
                + e_pos * FP8_DS_MLA_TOKEN_BYTES
            )
        if swa_len_t > 0:
            s_idx = swa_indices[t, :swa_len_t]
            s_block = s_idx // swa_block_size
            s_pos = s_idx - s_block * swa_block_size
            s_token_base = (
                s_block * swa_stride_block_bytes
                + s_pos * FP8_DS_MLA_TOKEN_BYTES
            )

        # concatenate extra + swa
        if extra_len_t > 0 and swa_len_t > 0:
            token_base = torch.cat([e_token_base, s_token_base])
            use_extra = torch.cat(
                [
                    torch.ones(extra_len_t, dtype=torch.bool, device=device),
                    torch.zeros(swa_len_t, dtype=torch.bool, device=device),
                ]
            )
            block_ids = torch.cat([e_block, s_block])
            pos_ids = torch.cat([e_pos, s_pos])
        elif extra_len_t > 0:
            token_base = e_token_base
            use_extra = torch.ones(extra_len_t, dtype=torch.bool, device=device)
            block_ids = e_block
            pos_ids = e_pos
        else:
            token_base = s_token_base
            use_extra = torch.zeros(swa_len_t, dtype=torch.bool, device=device)
            block_ids = s_block
            pos_ids = s_pos

        kv_len = total_len_t

        # --- load scales (UE8M0, 7 groups per token) ---
        # scale_offset = block * stride_block_bytes + block_size * TOKEN_BYTES
        #              + pos * SCALE_BYTES + group
        stride_per_tok = torch.where(
            use_extra, extra_stride_block_bytes, swa_stride_block_bytes
        )
        bs_per_tok = torch.where(use_extra, extra_block_size, swa_block_size)
        scale_base = (
            block_ids * stride_per_tok
            + bs_per_tok * FP8_DS_MLA_TOKEN_BYTES
            + pos_ids * FP8_DS_MLA_SCALE_BYTES
        )  # [kv_len]
        scale_offsets = scale_base.unsqueeze(-1) + arange_groups.unsqueeze(0)
        # gather: use clamped indices to avoid OOB in the unused branch
        so_flat = scale_offsets.reshape(-1).long()
        swa_s = swa_u8_flat[so_flat.clamp(max=swa_u8_flat.numel() - 1)]
        gathered = swa_s
        if has_extra:
            extra_s = extra_u8_flat[so_flat.clamp(max=extra_u8_flat.numel() - 1)]
            gathered = torch.where(
                use_extra.unsqueeze(-1).expand_as(scale_offsets).reshape(-1),
                extra_s,
                swa_s,
            )
        gathered_scales = gathered.reshape(kv_len, num_scale_groups)
        fp8_scale = torch.pow(2.0, gathered_scales.to(torch.float32) - 127.0)

        # --- load FP8 nope part (448 dims) and dequantize ---
        nope_offsets = token_base.unsqueeze(-1) + arange_fp8.unsqueeze(0)
        no_flat = nope_offsets.reshape(-1).long()
        swa_n = swa_fp8_flat[no_flat.clamp(max=swa_fp8_flat.numel() - 1)].to(
            torch.float32
        )
        nope_fp8 = swa_n
        if has_extra:
            extra_n = extra_fp8_flat[no_flat.clamp(max=extra_fp8_flat.numel() - 1)].to(
                torch.float32
            )
            nope_fp8 = torch.where(
                use_extra.unsqueeze(-1).expand_as(nope_offsets).reshape(-1),
                extra_n,
                swa_n,
            )
        nope_fp8 = nope_fp8.reshape(kv_len, fp8_dim)
        nope_dequant = nope_fp8 * fp8_scale.repeat_interleave(scale_group, dim=1)

        # --- load BF16 rope part (64 dims) ---
        rope_offsets = (
            (token_base.unsqueeze(-1) + fp8_dim) // 2 + arange_rope.unsqueeze(0)
        )
        ro_flat = rope_offsets.reshape(-1).long()
        swa_r = swa_bf16_flat[ro_flat.clamp(max=swa_bf16_flat.numel() - 1)].to(
            torch.float32
        )
        rope_vals = swa_r
        if has_extra:
            extra_r = extra_bf16_flat[
                ro_flat.clamp(max=extra_bf16_flat.numel() - 1)
            ].to(torch.float32)
            rope_vals = torch.where(
                use_extra.unsqueeze(-1).expand_as(rope_offsets).reshape(-1),
                extra_r,
                swa_r,
            )
        rope_vals = rope_vals.reshape(kv_len, rope_dim)

        # full K: [kv_len, 512]
        k = torch.cat([nope_dequant, rope_vals], dim=-1)

        # --- attention ---
        # torch.softmax uses natural exp. The Triton kernel uses exp2 with
        # sm_scale_log2 = scale*LOG2E; since exp2(x*LOG2E) = exp(x), the
        # equivalent natural-exp scale is just `scale`.
        qk = torch.mm(q_t, k.t()) * scale  # [num_heads, kv_len]

        if attn_sink is not None:
            # Sink logit in natural-exp space is the raw sink value.
            # (Triton: sink*LOG2E in base-2  ==  sink in natural exp.)
            sink_logit = attn_sink[:num_heads].to(torch.float32)  # [num_heads]
            qk_aug = torch.cat([sink_logit.unsqueeze(1), qk], dim=1)
        else:
            qk_aug = qk

        attn = torch.softmax(qk_aug, dim=-1)  # [num_heads, kv_len+1?]

        if attn_sink is not None:
            # Sink value is zero (Triton kernel initializes acc=0, so the
            # sink contributes to the denominator only, not the numerator).
            sink_v = torch.zeros(
                num_heads, 1, head_dim, device=device, dtype=torch.float32
            )
            v = torch.cat(
                [sink_v, k.unsqueeze(0).expand(num_heads, -1, -1)], dim=1
            )
        else:
            v = k.unsqueeze(0).expand(num_heads, -1, -1)

        out_t = torch.bmm(attn.unsqueeze(1), v).squeeze(1)  # [num_heads, 512]
        out[t] = out_t.to(torch.bfloat16)
