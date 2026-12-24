"""finetune/decoder/rules.py: the two definitions of a broken decode. numpy (and scipy for the 2 ms rule) only."""
import numpy as np
import pytest

from finetune.decoder.rules import dropouts, frames_db, shortfalls

SR = 24000


def voice(seconds, f0=200.0, seed=0):
    """A buzzy vowel: harmonics of f0 up to 3 kHz with a slow tremor, so it has energy in both bands."""
    t = np.arange(int(seconds * SR)) / SR
    y = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 16))
    return (0.2 * y * (1 + 0.1 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)


def test_identical_decode_has_no_event():
    y = voice(2.0)
    d = dropouts(y, y)
    assert d['drop'] == [] and d['add'] == [] and abs(d['gain_db']) < 0.01


def test_overall_gain_is_not_a_dropout():
    y = voice(2.0)
    d = dropouts(y, 0.25 * y)                      # 12 dB quieter everywhere
    assert d['drop'] == [] and d['gain_db'] == pytest.approx(-12.04, abs=0.1)


def test_a_silenced_stretch_is_a_dropout():
    y = voice(2.0)
    dec = y.copy()
    dec[int(1.0 * SR):int(1.1 * SR)] = 0.0         # 100 ms gone
    d = dropouts(y, dec)
    assert len(d['drop']) == 1
    t0, t1, down = d['drop'][0]
    assert 0.98 <= t0 <= 1.02 and 1.07 <= t1 <= 1.12 and down > 15


def test_a_20_ms_gap_is_below_the_dropout_rule():
    y = voice(2.0)
    dec = y.copy()
    dec[int(1.0 * SR):int(1.015 * SR)] = 0.0
    assert dropouts(y, dec)['drop'] == []


def test_silence_in_the_recording_is_never_a_dropout():
    y = voice(2.0)
    y[int(0.8 * SR):int(1.2 * SR)] = 0.0           # a pause
    dec = y.copy()
    assert dropouts(y, dec)['drop'] == []


def test_added_sound_is_reported():
    y = voice(2.0)
    y[int(0.8 * SR):int(1.2 * SR)] = 0.0
    dec = y.copy()
    dec[int(0.9 * SR):int(1.0 * SR)] = voice(0.1)
    assert len(dropouts(y, dec)['add']) == 1


def test_frames_are_10_ms():
    assert len(frames_db(np.zeros(SR, np.float32))) == 99


def test_a_10_ms_hole_is_a_shortfall_but_not_a_dropout():
    pytest.importorskip('scipy')
    y = voice(2.0)
    dec = y.copy()
    dec[int(1.0 * SR):int(1.012 * SR)] *= 0.05      # 12 ms, 26 dB down
    assert dropouts(y, dec)['drop'] == []
    s = shortfalls(y, dec)
    assert len(s['low']) == 1 and len(s['mid']) == 1
    assert 0.99 <= s['low'][0][0] <= 1.01
    assert s['low_active_s'] > 1.5


def test_identical_decode_has_no_shortfall():
    pytest.importorskip('scipy')
    y = voice(1.0)
    s = shortfalls(y, y)
    assert s['low'] == [] and s['mid'] == []
