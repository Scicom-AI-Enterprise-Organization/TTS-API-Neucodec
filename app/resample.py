"""Halve the sample rate of a float PCM stream (48 kHz -> 24 kHz).

Why: VoxCPM2 writes 48 kHz and this API has always answered 24 kHz PCM16, which clients assume without reading
the sample-rate header. A windowed-sinc low-pass (Kaiser, 95 taps, -6 dB at 11.3 kHz, about 80 dB down from 13 kHz)
runs before every second sample is kept, so nothing above the new Nyquist folds back.

Stateful: the output is the same however the stream is cut into chunks (tests/test_resample.py). The filter is
linear phase, so the audio comes out 47 input samples (1 ms) late and `flush()` hands back the tail.
Pure numpy: it runs in the API process on audio the engine has already produced.
"""
import numpy as np

TAPS = 95


def _lowpass(taps: int, cutoff: float, beta: float) -> np.ndarray:
    """Windowed-sinc low-pass. `cutoff` is a fraction of the input Nyquist frequency."""
    n = np.arange(taps) - (taps - 1) / 2
    h = cutoff * np.sinc(cutoff * n) * np.kaiser(taps, beta)
    return (h / h.sum()).astype(np.float32)


class Halve:
    def __init__(self, taps: int = TAPS, cutoff: float = 0.47, beta: float = 8.0):
        self.h = _lowpass(taps, cutoff, beta)
        self.hist = np.zeros(taps - 1, dtype=np.float32)   # the last taps-1 input samples
        self.phase = 0                                     # index, in the next filtered block, of the next sample kept

    def process(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if not len(x):
            return x
        z = np.concatenate([self.hist, x])
        y = np.convolve(z, self.h, mode='valid')           # one filtered sample per input sample
        out = y[self.phase::2]
        self.phase = (self.phase - len(y)) % 2
        self.hist = z[-(len(self.h) - 1):]
        return out.astype(np.float32, copy=False)

    def flush(self) -> np.ndarray:
        """The filter's delay worth of tail."""
        return self.process(np.zeros((len(self.h) - 1) // 2, dtype=np.float32))
