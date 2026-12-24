"""app/__init__.py: TTS_BACKEND picks what `app.main` is. Runs in subprocesses, imports nothing heavy."""
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(__file__), '..')


def run(code, **env):
    e = {k: v for k, v in os.environ.items() if k != 'TTS_BACKEND'}
    e.update(env)
    return subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=e, capture_output=True, text=True)


def test_default_is_lm_plus_neucodec_and_untouched():
    r = run("import app, sys; print(app.TTS_BACKEND, 'app.main' in sys.modules)")
    assert r.stdout.split() == ['neucodec', 'False'], r.stderr


def test_aliases():
    for v, want in (('neucodec', 'neucodec'), ('LM+NeuCodec', 'neucodec'), ('voxcpm2', 'voxcpm2'), ('VoxCPM', 'voxcpm2')):
        r = run("import app; print(app.TTS_BACKEND)", TTS_BACKEND=v)
        assert r.stdout.strip() == want, (v, r.stderr)


def test_unknown_backend_is_refused():
    r = run("import app", TTS_BACKEND='tacotron')
    assert r.returncode != 0 and 'TTS_BACKEND' in r.stderr


def test_voxcpm2_registers_a_stand_in_without_loading_anything():
    r = run("import app, sys; m = sys.modules['app.main']; "
            "print(type(m).__name__, 'app.voxcpm_main' in sys.modules, 'fastapi' in sys.modules)", TTS_BACKEND='voxcpm2')
    assert r.stdout.split() == ['_VoxCPMMain', 'False', 'False'], r.stderr


def test_other_modules_import_the_same_in_both_modes():
    for v in ('neucodec', 'voxcpm2'):
        r = run("from app.resample import Halve; from app.voices import parse; print('ok')", TTS_BACKEND=v)
        assert r.stdout.strip() == 'ok', (v, r.stderr)
