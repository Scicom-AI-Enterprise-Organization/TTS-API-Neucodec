"""Voices: what the `voice` field of a request selects.

A voice is any of: a LoRA checkpoint (the model fine-tuned to a speaker), a prompt clip with its transcript (the
model continues from it: closest clone) and a reference clip (timbre only). A voice with none of them is the
model speaking unprompted, which is what a fully fine-tuned model is.

    VOICES_FILE = voices.json:
    {"agent": {"lora": "loras/agent/step_0000200"},
     "husein": {"prompt_wav": "clips/husein.wav", "prompt_text": "what the clip says", "ref_wav": "clips/husein.wav"}}

Parsing is plain Python (tests/test_voices.py); `load()` talks to the engine: it registers each LoRA once and
encodes each clip once, at startup, so a request carries no audio work.
"""
import json
import os
from dataclasses import dataclass

KEYS = ('lora', 'prompt_wav', 'prompt_text', 'ref_wav')


@dataclass
class Voice:
    name: str
    lora: str | None = None            # checkpoint directory, then the engine's name for it
    prompt_wav: str | None = None
    prompt_text: str = ''
    ref_wav: str | None = None
    prompt_latents: bytes | None = None
    ref_latents: bytes | None = None


def parse(spec: dict, base: str = '') -> dict:
    """{'name': {...}} -> {'name': Voice}. Paths are made absolute against `base`; mistakes raise ValueError."""
    if not isinstance(spec, dict):
        raise ValueError('voices: expected an object of name -> settings')
    out = {}
    for name, v in spec.items():
        v = v or {}
        if not isinstance(v, dict):
            raise ValueError(f'voice {name!r}: expected an object, got {type(v).__name__}')
        extra = set(v) - set(KEYS)
        if extra:
            raise ValueError(f'voice {name!r}: unknown keys {sorted(extra)} (known: {list(KEYS)})')
        if v.get('prompt_wav') and not (v.get('prompt_text') or '').strip():
            raise ValueError(f'voice {name!r}: prompt_wav needs prompt_text, the words spoken in the clip')
        if v.get('prompt_text') and not v.get('prompt_wav'):
            raise ValueError(f'voice {name!r}: prompt_text without prompt_wav')
        path = lambda p: os.path.normpath(os.path.join(base, p)) if p else None
        out[name] = Voice(name=name, lora=path(v.get('lora')), prompt_wav=path(v.get('prompt_wav')),
                          prompt_text=(v.get('prompt_text') or '').strip(), ref_wav=path(v.get('ref_wav')))
    return out


def read(voices_file: str, speakers: list) -> dict:
    """VOICES_FILE if set, else the names in `speakers` as plain voices."""
    if not voices_file:
        return parse({s: {} for s in speakers})
    with open(voices_file, encoding='utf-8') as f:
        return parse(json.load(f), os.path.dirname(os.path.abspath(voices_file)))


def pick(voices: dict, name: str, default: str, unknown: str = 'default') -> Voice:
    """The voice a request named. An unknown name is the default voice, or a KeyError when `unknown` is 'error'."""
    if name in voices:
        return voices[name]
    if unknown == 'error' or default not in voices:
        raise KeyError(name)
    return voices[default]


async def load(voices: dict, engine) -> None:
    """Register every voice's LoRA and encode its clips with the engine."""
    clips = {}
    for v in voices.values():
        if v.lora:
            v.lora = await engine.register_lora(v.lora)
        for src, dst in (('prompt_wav', 'prompt_latents'), ('ref_wav', 'ref_latents')):
            p = getattr(v, src)
            if p:
                if p not in clips:
                    with open(p, 'rb') as f:
                        clips[p] = await engine.encode(f.read(), os.path.splitext(p)[1].lstrip('.') or 'wav')
                setattr(v, dst, clips[p])
