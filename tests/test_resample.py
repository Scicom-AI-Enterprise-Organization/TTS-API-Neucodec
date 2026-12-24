"""app/resample.py: the 48 kHz -> 24 kHz decimator. numpy only."""
import numpy as np

from app.resample import Halve, TAPS


def run(x, cuts):
    h, out, a = Halve(), [], 0
    for b in list(cuts) + [len(x)]:
        out.append(h.process(x[a:b]))
        a = b
    out.append(h.flush())
    return np.concatenate(out)


def tone(f, n=48000, sr=48000):
    return np.sin(2 * np.pi * f * np.arange(n) / sr).astype(np.float32)


def rms_db(y):
    return 10 * np.log10(np.mean(np.square(y, dtype=np.float64)) + 1e-20)


def test_same_output_however_the_stream_is_cut():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(20000).astype(np.float32)
    whole = run(x, [])
    for cuts in ([7680, 15360], [1, 2, 3, 4, 5], [9999], sorted(rng.choice(20000, 40, replace=False).tolist())):
        assert np.array_equal(run(x, cuts), whole)


def test_half_as_many_samples():
    for n in (48000, 48001, 7680, 3):
        y = run(np.zeros(n, dtype=np.float32), [])
        assert abs(len(y) - (n + (TAPS - 1) // 2) / 2) <= 1


def test_speech_band_passes_unchanged():
    for f in (100, 1000, 4000, 8000, 10000):
        y = run(tone(f), [])[200:-200]
        assert abs(rms_db(y) - rms_db(tone(f))) < 0.1, f


def test_nothing_folds_back_from_above_the_new_nyquist():
    for f in (13000, 16000, 20000, 23000):
        assert rms_db(run(tone(f), [])[200:-200]) < -70, f


def test_delay_is_the_filter_half_length():
    x = np.zeros(4800, dtype=np.float32)
    x[1000] = 1.0
    y = run(x, [])
    assert abs(int(np.argmax(np.abs(y))) - (1000 + (TAPS - 1) // 2) // 2) <= 1


def test_empty_chunk():
    h = Halve()
    assert len(h.process(np.zeros(0, dtype=np.float32))) == 0
