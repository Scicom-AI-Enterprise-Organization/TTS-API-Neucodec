"""What "broken" means for a decode, measured against the recording the codes were made from. numpy (and scipy for
the fine rule) only, so the tests run anywhere. Both signals are mono float arrays at 24 kHz, sample-aligned.

  dropouts    the decode goes quiet inside a word: a 10 ms frame where the recording is speaking (within 25 dB of its
              loudest frame) and the decode is 15 dB or more below it, for 30 ms or longer.
  shortfalls  the same idea at 2 ms, per band (low 0-700 Hz, mid 700-3500 Hz): the recording's band is within 20 dB
              of its own loudest value and the decode's is 8 dB or more below it, for 6 ms or longer. This is the
              scale at which a listener rejected decodes the 10 ms rule had passed (2026-12-23).
Overall gain is removed first (median level difference over the speaking frames), so a quieter decode is not a fault.
"""
import numpy as np

SR = 24000
BANDS = {'low': (0, 700), 'mid': (700, 3500)}


def frames_db(y, win=480, hop=240):
    """Level of each 20 ms frame, every 10 ms."""
    n = 1 + max(0, (len(y) - win) // hop)
    idx = np.arange(n)[:, None] * hop + np.arange(win)[None, :]
    return 10 * np.log10((np.asarray(y, np.float64)[idx] ** 2).mean(1) + 1e-12)


def events(mask, value, step, min_len):
    """Runs of True at least `min_len` steps long -> [(start s, end s, worst value)]."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    a, b = np.where(d == 1)[0], np.where(d == -1)[0]
    return [(round(float(i * step), 3), round(float(j * step), 3), round(float(value[i:j].max()), 1)) for i, j in zip(a, b) if j - i >= min_len]


def dropouts(ref, dec, down=15.0, min_ms=30):
    """-> {'drop': events, 'add': events, 'gain_db': float}. `add` is the reverse: the decode is loud where the recording is not."""
    n = min(len(ref), len(dec))
    a, b = frames_db(ref[:n]), frames_db(dec[:n])
    speaking = a > a.max() - 25
    gain = float(np.median((b - a)[speaking])) if speaking.any() else 0.0
    b = b - gain
    k = max(1, int(round(min_ms / 10)))
    return {'drop': events(speaking & ((a - b) > down), a - b, 0.01, k),
            'add': events((b > a.max() - 25) & ((b - a) > down), b - a, 0.01, k), 'gain_db': round(gain, 2)}


def band_envelope(y, lo, hi, win=192, hop=48):
    """Energy of one band in an 8 ms window, read every 2 ms (dB)."""
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, [lo, hi], btype='band', fs=SR, output='sos') if lo > 0 else butter(4, hi, btype='low', fs=SR, output='sos')
    z = sosfiltfilt(sos, np.asarray(y, np.float64)) ** 2
    w = np.hanning(win)
    return 10 * np.log10(np.convolve(z, w / w.sum(), mode='same')[::hop] + 1e-12)


def shortfalls(ref, dec, down=8.0, min_ms=6):
    """-> {'low': events, 'mid': events, 'low_active_s': s, 'mid_active_s': s}; rates are events per minute of active band."""
    n = min(len(ref), len(dec))
    out, gain = {}, None
    for name, (lo, hi) in BANDS.items():
        e0, e1 = band_envelope(ref[:n], lo, hi), band_envelope(dec[:n], lo, hi)
        if gain is None:
            sp = e0 > e0.max() - 25
            gain = float(np.median((e1 - e0)[sp])) if sp.any() else 0.0
        active = e0 > e0.max() - 20
        d = e0 - (e1 - gain)
        out[name] = events(active & (d > down), d, 0.002, max(1, int(round(min_ms / 2))))
        out[name + '_active_s'] = round(float(active.sum() * 0.002), 2)
    return out
