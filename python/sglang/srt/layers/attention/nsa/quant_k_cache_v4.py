import torch
import triton
import triton.language as tl

from sglang.srt.layers.attention.nsa.index_buf_accessor_v4 import NopeFp8RopeBf16Pack
from sglang.srt.layers.quantization.fp8_kernel import is_fp8_fnuz

fp8_dtype = torch.float8_e4m3fnuz if is_fp8_fnuz() else torch.float8_e4m3fn

# Ampere (SM_80/SM_86/SM_87) has no native FP8 tensor cores and Triton cannot
# compile `tl.float8e4nv` (E4M3) on these architectures — only fp8e4b15/fp8e5.
# The Triton quantization kernel below uses fp8e4nv, so on Ampere we fall back
# to the equivalent pure-PyTorch implementation (quant_to_nope_fp8_rope_bf16_pack)
# which performs the same FP8 E4M3 quantization via torch.cast (software path).
_USE_TRITON_KERNEL = True
if torch.cuda.is_available():
    _major, _minor = torch.cuda.get_device_capability(0)
    if _major < 8 or (_major == 8 and _minor < 9):
        _USE_TRITON_KERNEL = False


@triton.jit
def _quant_k_cache_fused_kernel(
    k_bf16_ptr,
    k_nope_fp8_ptr,
    k_rope_bf16_ptr,
    scale_k_nope_uint8_ptr,
    k_bf16_stride_0,
    k_nope_fp8_stride_0,
    k_rope_bf16_stride_0,
    scale_stride_0,
    DIM_NOPE: tl.constexpr,
    DIM_ROPE: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    NUM_TILES: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    EPS: tl.constexpr,
):
    token_id = tl.program_id(0)
    tile_id = tl.program_id(1)

    if tile_id == NUM_TILES:
        rope_range = tl.arange(0, TILE_SIZE)
        rope_mask = rope_range < DIM_ROPE

        in_rope_offsets = token_id * k_bf16_stride_0 + DIM_NOPE + rope_range
        rope_data = tl.load(k_bf16_ptr + in_rope_offsets, mask=rope_mask, other=0.0)

        out_rope_offsets = token_id * k_rope_bf16_stride_0 + rope_range
        tl.store(k_rope_bf16_ptr + out_rope_offsets, rope_data, mask=rope_mask)
    else:
        tile_range = tl.arange(0, TILE_SIZE)

        in_tile_offsets = token_id * k_bf16_stride_0 + tile_id * TILE_SIZE + tile_range
        x_bf16 = tl.load(k_bf16_ptr + in_tile_offsets)
        x_fp32 = x_bf16.to(tl.float32)

        abs_x = tl.abs(x_fp32)
        max_abs = tl.max(abs_x)
        max_abs_clamped = tl.maximum(max_abs, EPS)
        scale = max_abs_clamped / FP8_MAX

        log2_scale = tl.log2(scale)
        ceil_log2 = tl.math.ceil(log2_scale)
        scale_pow2_fp32 = tl.exp2(ceil_log2)
        scale_inv = 1.0 / scale_pow2_fp32
        x_scaled = x_fp32 * scale_inv
        x_fp8 = tl.clamp(x_scaled, FP8_MIN, FP8_MAX).to(k_nope_fp8_ptr.dtype.element_ty)

        out_fp8_offsets = (
            token_id * k_nope_fp8_stride_0 + tile_id * TILE_SIZE + tile_range
        )
        tl.store(k_nope_fp8_ptr + out_fp8_offsets, x_fp8)

        exponent = ceil_log2.to(tl.int32)
        scale_uint8 = (exponent + 127).to(tl.uint8)

        out_scale_offset = token_id * scale_stride_0 + tile_id
        tl.store(scale_k_nope_uint8_ptr + out_scale_offset, scale_uint8)


def quant_to_nope_fp8_rope_bf16_pack_triton(
    k_bf16: torch.Tensor,
) -> NopeFp8RopeBf16Pack:
    # Ampere fallback: Triton cannot compile fp8e4nv on SM < 8.9.
    # Use the equivalent pure-PyTorch path (same FP8 E4M3 quantization).
    if not _USE_TRITON_KERNEL:
        return quant_to_nope_fp8_rope_bf16_pack(k_bf16)

    assert k_bf16.dtype == torch.bfloat16
    num_tokens, hidden_dim = k_bf16.shape
    assert hidden_dim == 512
    dim_nope = 448
    dim_rope = 64
    tile_size = 64
    num_tiles = dim_nope // tile_size

    k_bf16 = k_bf16.contiguous()

    k_nope_fp8 = torch.empty(
        (num_tokens, dim_nope), dtype=fp8_dtype, device=k_bf16.device
    )
    k_rope_bf16 = torch.empty(
        (num_tokens, dim_rope), dtype=torch.bfloat16, device=k_bf16.device
    )
    scale_k_nope_ue8m0 = torch.empty(
        (num_tokens, num_tiles), dtype=torch.uint8, device=k_bf16.device
    )

    fp8_dtype_info = torch.finfo(fp8_dtype)

    grid = (num_tokens, num_tiles + 1)
    _quant_k_cache_fused_kernel[grid](
        k_bf16,
        k_nope_fp8,
        k_rope_bf16,
        scale_k_nope_ue8m0,
        k_bf16.stride(0),
        k_nope_fp8.stride(0),
        k_rope_bf16.stride(0),
        scale_k_nope_ue8m0.stride(0),
        DIM_NOPE=dim_nope,
        DIM_ROPE=dim_rope,
        TILE_SIZE=tile_size,
        NUM_TILES=num_tiles,
        FP8_MIN=fp8_dtype_info.min,
        FP8_MAX=fp8_dtype_info.max,
        EPS=1e-8,
    )

    return NopeFp8RopeBf16Pack(
        k_nope_fp8=k_nope_fp8,
        k_rope_bf16=k_rope_bf16,
        scale_k_nope_ue8m0=scale_k_nope_ue8m0,
    )


def quant_to_nope_fp8_rope_bf16_pack(k_bf16: torch.Tensor) -> NopeFp8RopeBf16Pack:
    assert k_bf16.dtype == torch.bfloat16
    _num_tokens, hidden_dim = k_bf16.shape
    assert hidden_dim == 512
    dim_nope = 448
    dim_rope = 64

    k_nope_bf16, k_rope_bf16 = k_bf16.split([dim_nope, dim_rope], dim=-1)

    tile_size = 64
    num_tiles = dim_nope // tile_size
    fp8_max = 448.0

    x = k_nope_bf16.contiguous().view(-1, num_tiles, tile_size).float()

    # Compute per-tile scale = ceil(amax / fp8_max) rounded up to power of 2.
    # This mirrors the Triton kernel (_quant_k_cache_fused_kernel lines 59-67).
    amax = x.abs().amax(dim=-1)  # [num_tokens, num_tiles]
    amax = torch.clamp(amax, min=1e-8)
    scale = amax / fp8_max  # [num_tokens, num_tiles]
    log2_scale = torch.log2(scale)
    ceil_log2 = torch.ceil(log2_scale)
    scale_pow2 = torch.exp2(ceil_log2)  # the actual scale factor (power of 2)

    # UE8M0 encoding: store the exponent as uint8 = ceil_log2 + 127.
    # (Mirrors Triton kernel line 76-77: exponent = ceil_log2; scale_uint8 = exponent + 127)
    scale_k_nope_ue8m0 = (ceil_log2 + 127).to(torch.uint8)  # [num_tokens, num_tiles]

    # Quantize: x_fp8 = clamp(x / scale_pow2, fp8_min, fp8_max)
    scale_inv = torch.exp2(-ceil_log2)  # = 1.0 / scale_pow2
    k_nope_fp8 = torch.clamp(
        x * scale_inv.unsqueeze(-1), -fp8_max, fp8_max
    ).to(fp8_dtype)
    k_nope_fp8 = k_nope_fp8.view(-1, dim_nope)

    return NopeFp8RopeBf16Pack(
        k_nope_fp8=k_nope_fp8,
        k_rope_bf16=k_rope_bf16.contiguous(),
        scale_k_nope_ue8m0=scale_k_nope_ue8m0,
    )
