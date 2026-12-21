"""decode_masked on padded mixed-length batches vs the stock decoder on each row alone (what tts-api serves)."""
import random, torch
from app.neucodec import NeuCodec
from app.codec_masked import decode_masked
torch.set_float32_matmul_precision('high')          # as app/main.py
codec = NeuCodec.from_pretrained("neuphonic/neucodec").eval().to("cuda")
hop = 480
random.seed(0); torch.manual_seed(0)
worst_snr, worst_max = 1e9, 0.0
for trial in range(12):
    B = random.choice([1, 2, 3, 5, 8])
    lens = [random.randint(20, 800) for _ in range(B)]
    Tp = max(lens) + random.choice([0, 7, 31, 64])
    codes = torch.randint(0, 65536, (B, Tp), device="cuda")
    out = decode_masked(codec, codes, torch.tensor(lens, device="cuda"))
    for b, n in enumerate(lens):
        with torch.no_grad():
            ref = codec.decode_code(codes[b:b + 1, :n].unsqueeze(1))[0, 0].float()
        got = out[b, 0, :n * hop].float()
        assert ref.shape == got.shape, (ref.shape, got.shape)
        err = (ref - got)
        snr = 10 * torch.log10(ref.pow(2).mean() / err.pow(2).mean().clamp_min(1e-20)).item()
        worst_snr, worst_max = min(worst_snr, snr), max(worst_max, err.abs().max().item())
    print(f"trial {trial}: B={B} Tpad={Tp} lens={lens} worst so far SNR {worst_snr:.1f} dB max|d| {worst_max:.2e}", flush=True)
# same rows, stock decoder batched by exact length (what CODEC_MERGE does) for scale: bit-identical by construction
print(f"RESULT masked vs stock-alone: worst SNR {worst_snr:.1f} dB, worst max|d| {worst_max:.2e}")
