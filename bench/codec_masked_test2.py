"""Where the masked-vs-stock difference comes from: TF32 on/off, padded or not, and stock TF32 vs stock fp32."""
import sys, random, torch
from app.neucodec import NeuCodec
from app.codec_masked import decode_masked
codec = NeuCodec.from_pretrained("neuphonic/neucodec").eval().to("cuda")
hop = 480
def snr(ref, got):
    return 10 * torch.log10(ref.pow(2).mean() / (ref - got).pow(2).mean().clamp_min(1e-30)).item()
def stock(codes, n):
    with torch.no_grad():
        return codec.decode_code(codes[None, None, :n])[0, 0].float()
random.seed(0); torch.manual_seed(0)
cases = [(8, [508, 473, 553, 286, 83, 581, 34, 115], 645), (1, [328], 328), (1, [328], 359), (2, [601, 247], 608)]
for prec in ["highest", "high"]:
    torch.set_float32_matmul_precision(prec)
    torch.backends.cudnn.allow_tf32 = prec == "high"
    for B, lens, Tp in cases:
        torch.manual_seed(B * 1000 + Tp)
        codes = torch.randint(0, 65536, (B, Tp), device="cuda")
        out = decode_masked(codec, codes, torch.tensor(lens, device="cuda"))
        s = [round(snr(stock(codes[b], n), out[b, 0, :n * hop].float()), 1) for b, n in enumerate(lens)]
        print(f"{prec:8s} B={B} Tpad={Tp}: masked vs stock SNR per row {s}", flush=True)
# stock TF32 vs stock fp32: the noise the served path already has
torch.manual_seed(5); codes = torch.randint(0, 65536, (600,), device="cuda")
torch.set_float32_matmul_precision("highest"); torch.backends.cudnn.allow_tf32 = False; a = stock(codes, 600)
torch.set_float32_matmul_precision("high"); torch.backends.cudnn.allow_tf32 = True; b = stock(codes, 600)
print(f"stock TF32 vs stock fp32 (600 tokens): SNR {snr(a, b):.1f} dB")
