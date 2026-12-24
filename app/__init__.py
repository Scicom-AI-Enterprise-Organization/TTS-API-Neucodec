"""Which backend `app.main` is.

    TTS_BACKEND=neucodec   (default) the LM + NeuCodec API: app/main.py, exactly as before.
    TTS_BACKEND=voxcpm2    the VoxCPM2 API: app/voxcpm_main.py, the same routes and request fields.

Both are started the same way (`uvicorn app.main:app`), so a deployment switches backend with one environment
variable. With the default nothing here runs beyond reading that variable. For voxcpm2, `app.main` is registered
as a stand-in that loads app/voxcpm_main.py on first use, so app/main.py (which loads NeuCodec at import) is never
executed and importing other parts of the package (the normalizers, the tests) stays as light as it was.
"""
import importlib
import os
import sys
import types

_ALIASES = {'neucodec': 'neucodec', 'lm': 'neucodec', 'llm': 'neucodec', 'lm+neucodec': 'neucodec',
            'llm+neucodec': 'neucodec', '': 'neucodec', 'voxcpm2': 'voxcpm2', 'voxcpm': 'voxcpm2'}
_raw = os.environ.get('TTS_BACKEND', 'neucodec').strip().lower()
if _raw not in _ALIASES:
    raise ValueError(f"TTS_BACKEND must be 'neucodec' (default) or 'voxcpm2', got {_raw!r}")
TTS_BACKEND = _ALIASES[_raw]


class _VoxCPMMain(types.ModuleType):
    """`app.main` when TTS_BACKEND=voxcpm2: becomes app.voxcpm_main the first time anything is asked of it."""

    def __getattr__(self, name):
        if name.startswith('__') and name.endswith('__'):
            raise AttributeError(name)
        impl = importlib.import_module('app.voxcpm_main')
        sys.modules['app.main'] = impl
        return getattr(impl, name)


if TTS_BACKEND == 'voxcpm2':
    sys.modules['app.main'] = _VoxCPMMain('app.main')
