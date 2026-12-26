"""Train NeuCodec's decoder backbone further against recordings, for one voice family.

    python -m finetune.decoder.train --data /data/dec --out /runs/voice-gan --mix clips=0.2,studio=0.4,chunks=0.4

Why: the released decoder drops parts of words when it decodes codes of studio speech (on 736 clips of one voice, 25
lose 30 to 140 ms of a word, and it falls 8 dB short of the recording for 6 ms or more about 35 to 65 times a minute).
The same codes through a backbone trained against the recordings drop nothing, so the codes carry the sound and the
decoder is what fails (finetune/decoder/README.md). The encoder, the codebook, `fc_post_a` and the inverse STFT stay as
released: the language model's codes mean what they meant.

Recipe (measured on a warm start in an earlier decoder project): learning rate 5e-5 (higher lost), multi-scale log-mel
L1 x30, least-squares GAN x1 and feature matching x1 against multi-period and multi-resolution discriminators that
start from random weights, AdamW (0.8, 0.9), gradient clip 1, EMA 0.999. `--no-gan` trains on the spectral loss alone;
a decoder trained that way removed the dropouts too but was rejected by ear in production, so the default has the GAN.
Scores peak before the losses do: checkpoints are kept every `--keep-every` steps and chosen by finetune.decoder.check
and by listening, not by loss.

  ml    multi-scale log-mel L1 to the recording
  adv   generator side of the GAN        fm   feature matching
  kd    log-mel L1 to what the released decoder writes for the same codes (off by default; it also teaches the faults)
  st    multi-resolution STFT loss on linear frequency (off by default; `--w ml=15,st=5,adv=1,fm=2`). Asked for after
        a listener and the spectrogram agreed that decoders trained on the mel loss are too smooth above 5 kHz
  tx    texture: the amount of frame-to-frame and bin-to-bin movement of the log spectrum, matched to the recording's
        (off by default). `ml` and `st` alone took the released decoder's grain from 6.9 to 4.8 dB in 2,000 steps

`--d-warmup N`: for the first N steps only the discriminators train. They start from random weights while the decoder
does not, and without this the spectral losses pull the decoder smooth before the discriminators can object. Each eval
prints `grain` (5 to 11 kHz) and `grain_lo`: how much the spectrum changes from frame to frame; the recordings' own
values are in the first log line.

`--encoder` trains the encoder too (needs prep_inputs.py): the acoustic branch, the semantic adapter and the mixing
layer, through the quantizer's straight-through gradient. w2v-BERT, the codebook and `fc_post_a` stay as released.
The CODES CHANGE, so every clip a language model trains on has to be encoded again with the trained encoder and the
model tuned on the new codes. `--stay` (x MSE between the new and the released latent in the codebook's 8 dimensions)
decides how far they move; each eval prints `agree`, the share of dev codes equal to the stored ones (the released
encoder itself reaches only `agree_released` on a crop, because a code depends on what surrounds it).
  stay  keep the latent near the released encoder's

`--lm-codes 0.7` (needs prep_lm.py): that share of the crops carries the codes the LANGUAGE MODEL writes for the
recording (teacher-forced, production's sampler) instead of the real ones, against the same audio. A decoder that only
ever saw real codes is clean on recordings and rough on the model's takes; this is what it meets in production. Each
eval then also prints `dev_lm` (the dev crops with the model's codes), and `best.pt` follows the two together.
"""
import argparse
import json
import math
import os
import random
import time

import torch

from .data import AudioCodes
from .disc import Discriminators, d_loss, g_loss
from .parts import SR, Decoder, Encoder, Frozen, load_codec, quantize, save_decoder


class MultiMel:
    """Log-mel L1 at seven window sizes (as DAC): short windows hold the onsets, long ones the harmonics."""

    def __init__(self, dev, wins=(32, 64, 128, 256, 512, 1024, 2048), mels=(5, 10, 20, 40, 80, 160, 320)):
        import librosa
        self.s = [(n, torch.hann_window(n, device=dev), torch.from_numpy(librosa.filters.mel(sr=SR, n_fft=n, n_mels=m)).float().to(dev))
                  for n, m in zip(wins, mels)]

    def __call__(self, y, ref):
        tot = 0.0
        for n, win, fb in self.s:
            a, b = (torch.log10((fb @ torch.stft(x, n, n // 4, window=win, return_complex=True).abs()).clamp(min=1e-5)) for x in (y, ref))
            tot = tot + (a - b).abs().mean()
        return tot / len(self.s)


class MultiSTFT:
    """Linear-frequency STFT loss at four window sizes (as Parallel WaveGAN): spectral convergence plus L1 of the log
    magnitude. Mel bands are wide above 5 kHz, so a mel loss alone leaves the top of the spectrum free to come out as
    smooth blobs; this one sees every bin."""

    def __init__(self, dev, wins=(256, 512, 1024, 2048)):
        self.s = [(n, torch.hann_window(n, device=dev)) for n in wins]

    def __call__(self, y, ref):
        tot = 0.0
        for n, win in self.s:
            a, b = (torch.stft(x, n, n // 4, window=win, return_complex=True).abs().clamp(min=1e-5) for x in (y, ref))
            tot = tot + torch.linalg.norm(b - a, dim=(1, 2)).div(torch.linalg.norm(b, dim=(1, 2)).clamp(min=1e-5)).mean() + (a.log() - b.log()).abs().mean()
        return tot / len(self.s)


class Texture:
    """Match how much the log spectrum moves, not where: the mean change between neighbouring frames (per bin) and
    between neighbouring bins (per frame set), on non-overlapping frames, against the recording's own. The L1 spectral
    losses pull noise-like detail to its average, which is smooth; this asks for the recording's amount of detail
    without saying which frame gets it."""

    def __init__(self, dev, wins=(256, 512, 1024), bins=True):
        self.s, self.bins = [(n, torch.hann_window(n, device=dev)) for n in wins], bins

    def __call__(self, y, ref):
        tot = 0.0
        for n, win in self.s:
            a, b = (torch.stft(x, n, n, window=win, center=False, return_complex=True).abs().clamp(min=1e-5) for x in (y, ref))
            e = b.pow(2).mean(1)
            act = e > e.amax(1, keepdim=True) * 1e-3                    # frames within 30 dB of the crop's loudest
            wt = (act[:, 1:] & act[:, :-1]).float()[:, None, :]
            wf = act.float()[:, None, :]
            a, b = a.log(), b.log()
            dt = lambda L: ((L[:, :, 1:] - L[:, :, :-1]).abs() * wt).sum(2) / wt.sum(2).clamp(min=1)
            df = lambda L: ((L[:, 1:, :] - L[:, :-1, :]).abs() * wf).sum(2) / wf.sum(2).clamp(min=1)
            tot = tot + (dt(a) - dt(b)).abs().mean()
            if self.bins:                                               # noise between the harmonics raises this one too
                tot = tot + (df(a) - df(b)).abs().mean()
        return tot / len(self.s)


class Harmonics:
    """Match how deep the harmonics stand out in voiced frames, band by band. The log magnitude of a band ripples with
    a period of one pitch; its Fourier component at the RECORDING's pitch period is the depth of that ripple, and noise
    between the harmonics lowers it. `Texture` cannot tell the two apart: both are detail."""

    def __init__(self, dev, wins=(1024, 2048), bands=((1000, 2500), (2500, 4000), (4000, 6000), (6000, 8000))):
        self.bands = bands
        self.s = []
        for n in wins:
            f, w = torch.arange(n // 2 + 1, device=dev) * SR / n, []
            for lo, hi in bands:
                t = torch.where((f >= lo) & (f < hi), torch.sin(math.pi * (f - lo) / (hi - lo)) ** 2, torch.zeros_like(f))
                w.append(t / t.sum())
            self.s.append((n, torch.hann_window(n, device=dev), torch.stack(w)))

    @staticmethod
    def pitch(x, win, n):
        """Windowed frames [B, T, n] of the recording -> pitch period in samples [B, T], voiced [B, T]."""
        X = torch.fft.rfft(x, 2 * n)
        f = torch.arange(n + 1, device=x.device) * SR / (2 * n)
        ac = torch.fft.irfft(X.abs().pow(2) * ((f >= 60) & (f <= 1000)))
        ww = torch.fft.irfft(torch.fft.rfft(win, 2 * n).abs().pow(2))
        lo, hi = SR // 400, SR // 70
        r = ac[..., lo:hi] / ac[..., :1].clamp(min=1e-9) / (ww[lo:hi] / ww[0])
        v, k = r.max(-1)
        e = x.pow(2).mean(-1)
        return k + lo, (v > 0.6) & (e > e.amax(1, keepdim=True) * 1e-3)

    def depth(self, y, ref):
        """-> [(depth of y, depth of ref)] per window size, each [voiced frames, bands], in nepers."""
        out = []
        for n, win, w in self.s:
            fy, fr = (x.unfold(1, n, n // 4) * win for x in (y, ref))
            with torch.no_grad():
                T, voiced = self.pitch(fr, win, n)
            rot = torch.exp(-2j * math.pi * torch.arange(n // 2 + 1, device=y.device)[None] * T[voiced][:, None] / n)
            d = []
            for x in (fy, fr):
                L = torch.fft.rfft(x[voiced]).abs().clamp(min=1e-5).log()
                m = L @ w.T                                              # the band's own level, taken out
                z = (L * rot) @ w.T.to(rot.dtype) - m * (rot @ w.T.to(rot.dtype))
                d.append(2 * z.abs())
            out.append(tuple(d))
        return out

    def __call__(self, y, ref):
        p = [(a - b).abs().mean() for a, b in self.depth(y, ref) if len(a)]
        return sum(p) / len(p) if p else y.sum() * 0.0


def grain(y, lo=5000, hi=11000, n=512):
    """Median change of the log magnitude between non-overlapping frames, per bin, where the band is active (dB).
    Studio recordings of one voice read about 7 in 5 to 11 kHz; a decoder that smears the top into smooth blobs reads 4.4."""
    S = torch.stft(y, n, n, window=torch.hann_window(n, device=y.device), center=False, return_complex=True).abs()
    f = torch.arange(S.shape[1], device=y.device) * SR / n
    S = S[:, (f >= lo) & (f < hi)]
    L = 20 * torch.log10(S + 1e-7)
    e = 10 * torch.log10(S.pow(2).mean(1) + 1e-12)
    act = e > torch.quantile(e, 0.95, dim=1, keepdim=True) - 25
    ok = (act[:, 1:] & act[:, :-1])[:, None, :].expand(-1, L.shape[1], -1)
    return (L[:, :, 1:] - L[:, :, :-1]).abs()[ok].median()


def mel_fn(dev):
    import librosa
    fb = torch.from_numpy(librosa.filters.mel(sr=SR, n_fft=1024, n_mels=80)).float().to(dev)
    win = torch.hann_window(1024, device=dev)
    return lambda y: torch.log((fb @ torch.stft(y, 1024, 256, window=win, return_complex=True).abs()).clamp(min=1e-5))


@torch.no_grad()
def evaluate(G, fz, batches, mm, mel, E=None, hm=None):
    G.eval()
    acc = {}
    for b in batches:
        codes, y = b[0], b[1]
        if E is None:
            g = fz.wave(*G(fz.emb(codes)))
        else:
            q, new = quantize(fz.codec, E(fz.codec, b[2], b[3]))
            L = q.shape[1]
            g, y, codes = fz.wave(*G(fz.codec.fc_post_a(q))), y[:, :L * 480], codes[:, :L]
            acc['agree'] = acc.get('agree', 0.0) + float((new == codes).float().mean()) / len(batches)
        for k, v in (('ml', mm(g, y)), ('mel', (mel(g) - mel(y)).abs().mean()), ('mel_released', (mel(g) - mel(fz.released(codes))).abs().mean()),
                     ('db', 10 * torch.log10(g.pow(2).mean() / y.pow(2).mean().clamp(min=1e-9))), ('grain', grain(g)), ('grain_lo', grain(g, 300, 4000))):
            acc[k] = acc.get(k, 0.0) + float(v) / len(batches)
        if hm is not None:                                              # depth of the harmonics in 4 to 8 kHz over the recording's
            h, r = hm.depth(g, y)[0]
            acc['harm'] = acc.get('harm', 0.0) + float(h[:, 2:].mean() / r[:, 2:].mean()) / len(batches)
    G.train()
    return {k: round(v, 4) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='the folder finetune.decoder.prep wrote')
    ap.add_argument('--out', required=True, help='run folder')
    ap.add_argument('--mix', required=True, help='share of each source in a batch, e.g. clips=0.2,studio=0.8')
    ap.add_argument('--init', default='', help='a decoder folder or checkpoint to start from (default: the released decoder)')
    ap.add_argument('--steps', type=int, default=20000)
    ap.add_argument('--frames', type=int, default=6400, help='code frames per step (crop length x crops)')
    ap.add_argument('--min-len', type=int, default=100)
    ap.add_argument('--max-len', type=int, default=300)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--lr-d', type=float, default=0.0, help='discriminators (default: --lr)')
    ap.add_argument('--warmup', type=int, default=1000)
    ap.add_argument('--wd', type=float, default=0.01)
    ap.add_argument('--ema', type=float, default=0.999)
    ap.add_argument('--w', default='ml=30,adv=1,fm=1')
    ap.add_argument('--encoder', action='store_true', help='train the encoder too (the codes change; see the docstring)')
    ap.add_argument('--lr-enc', type=float, default=0.0, help='encoder (default: --lr)')
    ap.add_argument('--stay', type=float, default=1.0, help='weight of the pull toward the released encoder (with --encoder)')
    ap.add_argument('--lm-codes', type=float, default=0.0, help="share of crops with the language model's codes (see the docstring)")
    ap.add_argument('--d-warmup', type=int, default=0, help='steps in which only the discriminators train')
    ap.add_argument('--tx-time', action='store_true', help='texture loss over time only, not over neighbouring bins')
    ap.add_argument('--no-gan', action='store_true')
    ap.add_argument('--hinge', action='store_true', help='hinge GAN losses instead of least squares')
    ap.add_argument('--seg', type=int, default=48000, help='samples of each crop the discriminators see')
    ap.add_argument('--clip', type=float, default=1.0)
    ap.add_argument('--eval-every', type=int, default=1000)
    ap.add_argument('--keep-every', type=int, default=2500)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    W = {k: float(v) for k, v in (x.split('=') for x in a.w.split(','))}
    mix = {k: float(v) for k, v in (x.split('=') for x in a.mix.split(','))}
    ls = not a.hinge

    dev = 'cuda'
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(a.out, exist_ok=True)

    codec = load_codec(dev)
    G = Decoder(codec)
    if a.init:
        from .parts import load_decoder_into
        tmp = load_decoder_into(load_codec('cpu'), a.init)        # a second codec, not a deep copy: weight norm refuses deepcopy
        G = Decoder(tmp)
        del tmp
    G = G.to(dev).train()
    ema = Decoder(codec).to(dev).requires_grad_(False).eval()
    ema.load_state_dict(G.state_dict())
    fz = Frozen(codec)
    E = ema_e = E0 = None
    if a.encoder:
        E = Encoder(codec).to(dev).train()
        ema_e = Encoder(codec).to(dev).requires_grad_(False).eval()
        E0 = Encoder(codec).to(dev).requires_grad_(False).eval()          # the released encoder, the anchor
        W.setdefault('stay', a.stay)
        proj = codec.generator.quantizer.project_in

    assert not (a.encoder and a.lm_codes), '--lm-codes is for the decoder alone'
    use_lm = a.lm_codes > 0
    train = AudioCodes(a.data, list(mix), 'train', min_frames=a.min_len, inputs=a.encoder, lm=use_lm)
    mix = {k: v for k, v in mix.items() if k in train.by_src}
    dev_set = AudioCodes(a.data, list(mix), 'dev', min_frames=250, inputs=a.encoder, lm=use_lm)
    drng = random.Random(1234)
    dev_batches = [tuple(x.to(dev) for x in dev_set.batch(drng, 250, 16)) for _ in range(6)]
    drng = random.Random(1234)                                         # the same crops, the model's codes
    dev_lm = [tuple(x.to(dev) for x in dev_set.batch(drng, 250, 16, lm=1.0)) for _ in range(6)] if use_lm else []
    mm, mel, ms, tx = MultiMel(dev), mel_fn(dev), MultiSTFT(dev), Texture(dev, bins=not a.tx_time)
    hm = Harmonics(dev)
    with torch.no_grad():                                             # what the released decoder scores on the same clips
        ref = {'ml': 0.0, 'mel': 0.0, 'db': 0.0}
        for b in dev_batches:
            codes, y = b[0], b[1]
            if a.encoder:
                c0 = quantize(codec, E0(codec, b[2], b[3]))[1]
                ref['agree_released'] = ref.get('agree_released', 0.0) + float((c0 == codes[:, :c0.shape[1]]).float().mean()) / len(dev_batches)
            ty = fz.released(codes)
            ref['ml'] += float(mm(ty, y)) / len(dev_batches)
            ref['mel'] += float((mel(ty) - mel(y)).abs().mean()) / len(dev_batches)
            ref['db'] += float(10 * torch.log10(ty.pow(2).mean() / y.pow(2).mean().clamp(min=1e-9))) / len(dev_batches)
            h, r = hm.depth(ty, y)[0]
            ref['harm'] = ref.get('harm', 0.0) + float(h[:, 2:].mean() / r[:, 2:].mean()) / len(dev_batches)
            ref['grain'] = ref.get('grain', 0.0) + float(grain(ty)) / len(dev_batches)
            ref['grain_recording'] = ref.get('grain_recording', 0.0) + float(grain(y)) / len(dev_batches)
            ref['grain_lo_recording'] = ref.get('grain_lo_recording', 0.0) + float(grain(y, 300, 4000)) / len(dev_batches)
        for codes, y in dev_lm:
            ty = fz.released(codes)
            ref['ml_lm'] = ref.get('ml_lm', 0.0) + float(mm(ty, y)) / len(dev_lm)
            ref['mel_lm'] = ref.get('mel_lm', 0.0) + float((mel(ty) - mel(y)).abs().mean()) / len(dev_lm)
    print(json.dumps({'out': a.out, 'params_m': round(sum(p.numel() for p in G.parameters()) / 1e6, 2), 'train_hours': train.hours,
                      'dev_hours': dev_set.hours, 'mix': mix, 'released_dev': {k: round(v, 4) for k, v in ref.items()}, 'args': vars(a)}), flush=True)

    betas = (0.8, 0.9)
    decay = [p for p in G.parameters() if p.ndim > 1]
    rest = [p for p in G.parameters() if p.ndim <= 1]
    groups = [{'params': decay, 'weight_decay': a.wd, 'base': a.lr}, {'params': rest, 'weight_decay': 0.0, 'base': a.lr}]
    if E is not None:
        groups.append({'params': list(E.parameters()), 'weight_decay': 0.0, 'base': a.lr_enc or a.lr})
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=betas)
    D = opt_d = None
    if not a.no_gan:
        D = Discriminators().to(dev)
        opt_d = torch.optim.AdamW(D.parameters(), lr=a.lr_d or a.lr, betas=betas, weight_decay=0.0)
    # quadratic warm-up, then a straight line down to an eighth of the peak
    sched = lambda s: (s / a.warmup) ** 2 if s < a.warmup else 1.0 - 0.875 * (s - a.warmup) / max(1, a.steps - a.warmup)
    log = open(f'{a.out}/log.jsonl', 'a')
    best, t0, run = 1e9, time.time(), {}

    def keep(path, step):
        torch.save({'state': ema.state_dict(), 'step': step, **({'enc': ema_e.state_dict()} if E is not None else {})}, path)

    for step in range(1, a.steps + 1):
        F = rng.randint(a.min_len, a.max_len)
        b = [x.to(dev) for x in train.batch(rng, F, max(2, a.frames // F), mix, lm=a.lm_codes)]
        codes, yr = b[0], b[1]
        g_on = step > a.d_warmup
        if E is None:
            with torch.no_grad():
                e = fz.emb(codes)
            with torch.set_grad_enabled(g_on):
                y = fz.wave(*G(e))
            parts = {'ml': mm(y, yr)}
        else:
            z = E(codec, b[2], b[3])
            q, new = quantize(codec, z)
            L = q.shape[1]
            yr, codes = yr[:, :L * 480], codes[:, :L]
            y = fz.wave(*G(codec.fc_post_a(q)))
            with torch.no_grad():
                z0 = E0(codec, b[2], b[3])
                run['agree0'] = run.get('agree0', 0.0) + float((new == quantize(codec, z0)[1]).float().mean())
            parts = {'ml': mm(y, yr), 'stay': torch.nn.functional.mse_loss(proj(z), proj(z0))}
        if W.get('kd'):
            parts['kd'] = (mel(y) - mel(fz.released(codes))).abs().mean()
        if W.get('st'):
            parts['st'] = ms(y, yr)
        if W.get('tx'):
            parts['tx'] = tx(y, yr)
        if W.get('hm'):
            parts['hm'] = hm(y, yr)
        for g in opt.param_groups:
            g['lr'] = g['base'] * sched(max(step - a.d_warmup, 0))
        if D is not None:
            for g in opt_d.param_groups:
                g['lr'] = (a.lr_d or a.lr) * sched(step)
            o = rng.randrange(0, y.shape[1] - a.seg + 1) if y.shape[1] > a.seg else 0
            sr_, sf_ = yr[:, o:o + a.seg], y[:, o:o + a.seg]
            dl = d_loss(D(sr_), D(sf_.detach()), ls)
            opt_d.zero_grad(set_to_none=True)
            dl.backward()
            torch.nn.utils.clip_grad_norm_(D.parameters(), a.clip)
            opt_d.step()
            if g_on:
                D.requires_grad_(False)
                with torch.no_grad():
                    real = D(sr_)
                parts['adv'], parts['fm'] = g_loss(real, D(sf_), ls)
                D.requires_grad_(True)
            run['d'] = run.get('d', 0.0) + float(dl.detach())
        loss = sum(W.get(k, 0.0) * v for k, v in parts.items())
        gn = 0.0
        if g_on:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(G.parameters(), a.clip)
            if E is not None:
                torch.nn.utils.clip_grad_norm_(E.parameters(), a.clip)
            opt.step()
        with torch.no_grad():
            d = min(a.ema, (1 + step) / (10 + step))
            for pe, ps in zip(ema.parameters(), G.parameters()):
                pe.lerp_(ps, 1 - d)
            if E is not None:
                for pe, ps in zip(ema_e.parameters(), E.parameters()):
                    pe.lerp_(ps, 1 - d)
        for k, v in parts.items():
            run[k] = run.get(k, 0.0) + float(v.detach())
        run['gn'] = run.get('gn', 0.0) + float(gn)
        if not math.isfinite(float(loss.detach())):
            print('NOT_FINITE', step, flush=True)
            raise SystemExit(1)
        if step % 100 == 0:
            r = {'step': step, 'lr': round(a.lr * sched(step), 7), 's_per_step': round((time.time() - t0) / step, 3), **{k: round(v / 100, 4) for k, v in run.items()}}
            run = {}
            if step % a.eval_every == 0 or step == a.steps:
                r['dev'] = evaluate(ema, fz, dev_batches, mm, mel, ema_e, hm)
                if dev_lm:
                    r['dev_lm'] = evaluate(ema, fz, dev_lm, mm, mel, None, hm)
                keep(f'{a.out}/last.tmp', step)
                os.replace(f'{a.out}/last.tmp', f'{a.out}/last.pt')
                if step % a.keep_every == 0 or step == a.steps:
                    keep(f'{a.out}/s{step}.pt', step)
                score = r['dev']['ml'] + (r['dev_lm']['ml'] if dev_lm else 0.0)
                if score < best:
                    best = score
                    keep(f'{a.out}/best.pt', step)
                print(json.dumps(r), flush=True)
            elif step % 500 == 0:
                print(json.dumps(r), flush=True)
            log.write(json.dumps(r) + '\n')
            log.flush()
    save_decoder(ema, f'{a.out}/decoder', {'step': a.steps, 'mix': mix, 'lr': a.lr, 'gan': not a.no_gan, 'lm_codes': a.lm_codes, 'w': W, 'd_warmup': a.d_warmup})
    print('TRAIN_DONE', flush=True)


if __name__ == '__main__':
    main()
