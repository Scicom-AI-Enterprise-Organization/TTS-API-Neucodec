"""Codec CUDA graphs sharing one pool give the same audio as eager, replayed interleaved across shapes."""
import torch
from app.neucodec import NeuCodec
from app.wrapper import CUDAGraphsWrapper
codec = NeuCodec.from_pretrained("neuphonic/neucodec").eval().to("cuda")
fn = lambda x: codec.decode_code(x.unsqueeze(1))
import sys
s = torch.cuda.Stream(); pool = torch.cuda.graph_pool_handle() if sys.argv[1:] != ["nopool"] else None
print("pool", pool is not None)
shapes = [(1, 47), (1, 233), (4, 121), (8, 269), (1, 191)]
g = {sh: CUDAGraphsWrapper.wrap(fn, [torch.zeros(sh, dtype=torch.long, device="cuda")], stream=s, pool=pool) for sh in shapes}
torch.manual_seed(0)
worst = 0.0
for it in range(3):
    for sh in shapes[::-1] if it % 2 else shapes:
        x = torch.randint(0, 65536, sh, device="cuda")
        with torch.no_grad():
            ref = fn(x).float()
            torch.cuda.synchronize()
            with torch.cuda.stream(s):      # as the app calls it: inside the compute stream
                out = g[sh](x).float().clone()
        torch.cuda.synchronize()
        d = (ref - out).abs().max().item(); worst = max(worst, d)
        print(sh, "max |graph - eager|", f"{d:.2e}", "peak", f"{ref.abs().max().item():.3f}")
print("WORST", worst, "pool memory MiB", torch.cuda.memory_reserved() >> 20)
