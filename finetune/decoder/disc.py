"""The discriminators a vocoder is trained against (as Vocos uses them): multi-period on the waveform (HiFi-GAN) and
multi-resolution on the complex STFT split in frequency bands (DAC). Least-squares or hinge losses, feature matching."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import weight_norm


class PeriodD(nn.Module):
    def __init__(self, period):
        super().__init__()
        self.period = period
        ch = [1, 32, 128, 512, 1024]
        self.convs = nn.ModuleList([weight_norm(nn.Conv2d(ch[i], ch[i + 1], (5, 1), (3, 1), padding=(2, 0))) for i in range(4)]
                                   + [weight_norm(nn.Conv2d(1024, 1024, (5, 1), 1, padding=(2, 0)))])
        self.post = weight_norm(nn.Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    def forward(self, y):                                    # [B, T]
        B, T = y.shape
        if T % self.period:
            y = F.pad(y[:, None], (0, self.period - T % self.period), 'reflect')[:, 0]
        x = y.reshape(B, 1, -1, self.period)
        feats = []
        for c in self.convs:
            x = F.leaky_relu(c(x), 0.1)
            feats.append(x)
        x = self.post(x)
        feats.append(x)
        return x.flatten(1), feats


class ResolutionD(nn.Module):
    BANDS = ((0.0, 0.1), (0.1, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0))

    def __init__(self, n_fft, ch=32):
        super().__init__()
        self.n_fft = n_fft
        self.register_buffer('win', torch.hann_window(n_fft), persistent=False)
        bins = n_fft // 2 + 1
        self.bands = [(int(a * bins), int(b * bins)) for a, b in self.BANDS]

        def stack():
            return nn.ModuleList([weight_norm(nn.Conv2d(2, ch, (3, 9), (1, 1), padding=(1, 4)))]
                                 + [weight_norm(nn.Conv2d(ch, ch, (3, 9), (1, 2), padding=(1, 4))) for _ in range(3)]
                                 + [weight_norm(nn.Conv2d(ch, ch, (3, 3), (1, 1), padding=(1, 1)))])

        self.stacks = nn.ModuleList(stack() for _ in self.bands)
        self.post = weight_norm(nn.Conv2d(ch, 1, (3, 3), (1, 1), padding=(1, 1)))

    def forward(self, y):
        s = torch.view_as_real(torch.stft(y, self.n_fft, self.n_fft // 4, window=self.win, normalized=True, return_complex=True))
        s = s.permute(0, 3, 2, 1)                            # [B, 2, frames, bins]
        feats, outs = [], []
        for (a, b), stack in zip(self.bands, self.stacks):
            x = s[..., a:b]
            for i, c in enumerate(stack):
                x = F.leaky_relu(c(x), 0.1)
                if i > 0:
                    feats.append(x)
            outs.append(x)
        x = self.post(torch.cat(outs, dim=-1))
        feats.append(x)
        return x.flatten(1), feats


class Discriminators(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11), ffts=(2048, 1024, 512)):
        super().__init__()
        self.mpd = nn.ModuleList(PeriodD(p) for p in periods)
        self.mrd = nn.ModuleList(ResolutionD(n) for n in ffts)

    def forward(self, y):
        """-> [(weight, score, feats)] over the sub-discriminators; the resolution ones weigh 0.1 as in Vocos."""
        return [(1.0, *d(y)) for d in self.mpd] + [(0.1, *d(y)) for d in self.mrd]


def d_loss(real, fake, ls=True):
    n = sum(w for w, _, _ in real)
    if ls:
        return sum(w * ((1 - r).pow(2).mean() + f.pow(2).mean()) for (w, r, _), (_, f, _) in zip(real, fake)) / n
    return sum(w * (F.relu(1 - r).mean() + F.relu(1 + f).mean()) for (w, r, _), (_, f, _) in zip(real, fake)) / n


def g_loss(real, fake, ls=True):
    """Adversarial and feature-matching terms for the generator (the real pass is only read for its features)."""
    n = sum(w for w, _, _ in fake)
    adv = sum(w * ((1 - f).pow(2).mean() if ls else F.relu(1 - f).mean()) for w, f, _ in fake) / n
    fm = sum(w * sum((a.detach() - b).abs().mean() for a, b in zip(fr, ff)) / len(ff) for (w, _, fr), (_, _, ff) in zip(real, fake)) / n
    return adv, fm
