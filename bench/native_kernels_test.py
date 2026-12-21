"""app/lm_native/kernels.py against the FlashInfer ops it replaces (rmsnorm x2, rope, append)."""
import os, sys, time, torch, flashinfer
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.lm_native.kernels import qk_norm_rope_cache
torch.manual_seed(0); dev = 'cuda'; hq, hkv, d, ps, pages, eps = 16, 8, 128, 16, 256, 1e-6
theta = 1e6
inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=dev) / d))
fr = torch.outer(torch.arange(8192, dtype=torch.float, device=dev), inv)
cos_sin = torch.cat([fr.cos(), fr.sin()], -1).contiguous()
qw = torch.randn(d, device=dev, dtype=torch.bfloat16); kw = torch.randn(d, device=dev, dtype=torch.bfloat16)
for T in (1, 4, 64, 700):
    qkv = torch.randn(T, (hq + 2 * hkv) * d, device=dev, dtype=torch.bfloat16) * 3
    pos = torch.randint(0, 8000, (T,), device=dev, dtype=torch.int32)
    slots = torch.randperm(pages * ps, device=dev)[:T]
    # reference: what model.py did before (FlashInfer ops)
    q, k, v = qkv.split([hq * d, hkv * d, hkv * d], -1)
    qr = flashinfer.norm.rmsnorm(q.view(T, hq, d), qw, eps); kr = flashinfer.norm.rmsnorm(k.view(T, hkv, d), kw, eps)
    flashinfer.apply_rope_with_cos_sin_cache_inplace(pos, qr.view(T, -1), kr.view(T, -1), d, cos_sin, is_neox=True)
    kc = torch.zeros(pages, ps, hkv, d, device=dev, dtype=torch.bfloat16); vc = torch.zeros_like(kc)
    qo = torch.empty(T, hq, d, device=dev, dtype=torch.bfloat16)
    qk_norm_rope_cache(qkv, qo, kc, vc, qw, kw, cos_sin, pos, slots, hq, hkv, d, eps)
    kg = kc.view(-1, hkv, d)[slots]; vg = vc.view(-1, hkv, d)[slots]
    print(f'T={T:4d} q err {(qo.float() - qr.float()).abs().max().item():.4f}  k err {(kg.float() - kr.float()).abs().max().item():.4f}'
          f'  v exact {torch.equal(vg, v.reshape(T, hkv, d))}  |q| {qr.float().abs().max().item():.1f}')
    for _ in range(3): qk_norm_rope_cache(qkv, qo, kc, vc, qw, kw, cos_sin, pos, slots, hq, hkv, d, eps)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(200): qk_norm_rope_cache(qkv, qo, kc, vc, qw, kw, cos_sin, pos, slots, hq, hkv, d, eps)
    torch.cuda.synchronize(); print(f'         fused {1e6 * (time.perf_counter() - t0) / 200:.1f} us/call (eager, incl. launch)')
