"""Per-kernel GPU time of one native decode forward (eager, B rows, ~300 keys each): torch.profiler."""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import AutoTokenizer
from app.lm_native.engine import Engine
import flashinfer
path = open('/work/model.path').read().strip()
eng = Engine(path, AutoTokenizer.from_pretrained(path), cuda_graph=False, max_seqs=64, kv_gb=4)
SPLIT = os.environ.get('SPLIT', '1') == '1'
m, ps, dev = eng.m, eng.page_size, eng.device
B = int(os.environ.get('B', '4')); K = 300
w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(eng.ws, 'NHD', use_tensor_cores=os.environ.get('TC', '1') == '1',
                                                  backend='fa2')
npg = (K + ps - 1) // ps
idx = torch.arange(1, 1 + B * npg, dtype=torch.int32)
w.plan(torch.arange(0, B * npg + 1, npg, dtype=torch.int32), idx, torch.full((B,), K - (npg - 1) * ps, dtype=torch.int32),
       m.hq, m.hkv, m.d, ps, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16, disable_split_kv=not SPLIT)
ids = torch.randint(151670, 200000, (B,), device=dev, dtype=torch.int32)
pos = torch.full((B,), K - 1, device=dev, dtype=torch.int32)
last = torch.arange(B, device=dev)
kv = (torch.arange(B, dtype=torch.int32, device=dev), pos, idx.to(dev), torch.arange(0, B * npg + 1, npg, dtype=torch.int32, device=dev),
      torch.full((B,), K - (npg - 1) * ps, dtype=torch.int32, device=dev))
for _ in range(5): m.forward(ids, pos, kv, last, w)
torch.cuda.synchronize()
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CUDA]) as prof:
    for _ in range(20): m.forward(ids, pos, kv, last, w)
    torch.cuda.synchronize()
rows = sorted(((e.key, e.device_time_total / 20, e.count / 20) for e in prof.key_averages()), key=lambda r: -r[1])
tot = sum(r[1] for r in rows)
print(f'B={B} total GPU us per forward: {tot:.0f}')
for k, t, c in rows[:14]:
    print(f'{t:8.1f} us  x{c:5.1f}  {k[:110]}')
