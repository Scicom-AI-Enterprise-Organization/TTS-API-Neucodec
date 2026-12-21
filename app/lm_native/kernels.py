"""Triton kernels for the native LM's hot path.

qk_norm_rope_cache: after the QKV GEMM, ONE kernel does what took four (q RMSNorm, k RMSNorm, RoPE, KV append):
per (token, head) program, it reads the head from the QKV output, RMS-normalises q and k heads with their own
weight, applies NeoX RoPE at the token's position, writes q to a contiguous [T, hq, d] buffer and k / v straight
into the paged KV cache at the token's slot (page * page_size + offset). Numerics follow HF / vLLM Qwen3: the norm
in float32, the normalised value rounded to bf16 before the weight, RoPE in float32 from the float32 cos/sin table.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _qk_norm_rope_cache(qkv_ptr, qkv_stride, q_out_ptr, k_cache_ptr, v_cache_ptr, qw_ptr, kw_ptr, cos_sin_ptr,
                        pos_ptr, slot_ptr, eps, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr):
    t = tl.program_id(0)
    h = tl.program_id(1)                     # 0..HQ-1: q heads, HQ..HQ+HKV-1: k heads (+ their v head)
    half: tl.constexpr = D // 2
    i = tl.arange(0, half)
    row = qkv_ptr + t * qkv_stride
    pos = tl.load(pos_ptr + t).to(tl.int64)
    cos = tl.load(cos_sin_ptr + pos * D + i)
    sin = tl.load(cos_sin_ptr + pos * D + half + i)
    is_q = h < HQ
    off = h * D                              # q heads first, then k heads, in the fused QKV output
    x1 = tl.load(row + off + i).to(tl.float32)
    x2 = tl.load(row + off + half + i).to(tl.float32)
    r = tl.rsqrt((tl.sum(x1 * x1, 0) + tl.sum(x2 * x2, 0)) / D + eps)
    wptr = tl.where(is_q, qw_ptr, kw_ptr)
    w1 = tl.load(wptr + i).to(tl.float32)
    w2 = tl.load(wptr + half + i).to(tl.float32)
    # HF Qwen3RMSNorm: weight * (x * rsqrt(var + eps)).to(bf16), the product rounded to bf16 again
    n1 = ((x1 * r).to(tl.bfloat16).to(tl.float32) * w1).to(tl.bfloat16).to(tl.float32)
    n2 = ((x2 * r).to(tl.bfloat16).to(tl.float32) * w2).to(tl.bfloat16).to(tl.float32)
    o1 = (n1 * cos - n2 * sin).to(tl.bfloat16)
    o2 = (n2 * cos + n1 * sin).to(tl.bfloat16)
    if is_q:
        dst = q_out_ptr + (t * HQ + h) * D
        tl.store(dst + i, o1)
        tl.store(dst + half + i, o2)
    else:
        j = h - HQ
        slot = tl.load(slot_ptr + t).to(tl.int64)
        dst = k_cache_ptr + (slot * HKV + j) * D
        tl.store(dst + i, o1)
        tl.store(dst + half + i, o2)
        v = tl.load(row + (HQ + HKV + j) * D + tl.arange(0, D))
        tl.store(v_cache_ptr + (slot * HKV + j) * D + tl.arange(0, D), v)


def qk_norm_rope_cache(qkv: torch.Tensor, q_out: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                       q_w: torch.Tensor, k_w: torch.Tensor, cos_sin: torch.Tensor, pos: torch.Tensor,
                       slots: torch.Tensor, hq: int, hkv: int, d: int, eps: float) -> None:
    """qkv [T, (hq + 2 hkv) d] bf16 (row stride may be > width), q_out [T, hq, d], k_cache / v_cache
    [pages, page_size, hkv, d] contiguous, cos_sin float32 [max_pos, d], pos / slots int [T]."""
    T = qkv.shape[0]
    _qk_norm_rope_cache[(T, hq + hkv)](qkv, qkv.stride(0), q_out, k_cache, v_cache, q_w, k_w, cos_sin, pos, slots,
                                        eps, HQ=hq, HKV=hkv, D=d, num_warps=1)
