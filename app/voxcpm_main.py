"""The TTS API on VoxCPM2: the same routes and request fields as app/main.py (the LM + NeuCodec backend), with
openbmb/VoxCPM2 on the nanovllm-voxcpm engine behind them.

    TTS_BACKEND=voxcpm2 uvicorn app.main:app --host 0.0.0.0 --port 9091 --workers 1

One worker: the engine is one process per GPU, started from this one. The request models, the response shapes and
the text normalization below are the same code as in app/main.py (copied, because that module loads its own
model at import); a change to either copy belongs in both.
"""
from app.voxcpm_env import *

from typing import Literal, Optional
import re
import json
import base64
import struct
import asyncio
import io
import time
import wave
import tempfile
import collections
from fastapi import FastAPI, Request, HTTPException, File, Form
from fastapi.responses import StreamingResponse, FileResponse, Response, JSONResponse
from pydantic import BaseModel, Field, AliasChoices
from huggingface_hub import hf_hub_download
from app.normalizer import load as load_normalizer, to_cardinal
from app.normalizer.chinese import normalize_chinese, is_chinese_dominant, CJK_RE, KANA_RE
from app.llm_normalizer import (llm_normalize, needs_normalization, has_unspoken, mail_words, LLMNormalizerError,
                                NormalizerMode, fallback_language)
from app.spoken_normalizer import normalize as spoken_normalize
from app import tracing
from app import metrics
from app import voices as voice_table
from app.engine import Engine, EngineDead
from app.fade import fade_in_pcm16
from app.resample import Halve
from app.timestretch import WSOLA, float_to_pcm16, pcm16_to_float, MIN_RATE, MAX_RATE
from app.rules import *
import numpy as np
try:
    import sentry_sdk
except Exception:
    sentry_sdk = None
try:
    import wan
except Exception:
    try:
        # pre-rename package name; a venv provisioned before the repo became `wan` still has this one
        import fastapi_loki_tempo as wan
    except Exception:
        wan = None

if sentry_sdk is not None and len(SENTRY_DSN):
    sentry_sdk.init(dsn=SENTRY_DSN, send_default_pii=True)

def _suppress_asgi_message_spans():
    """Default OTel's ASGI middleware to dropping its per-message spans.

    That instrumentation opens one span per ASGI *event*. A streaming TTS response reads
    the vLLM stream line by line and polls `request.is_disconnected()` as it goes -- and
    every such poll is a real ASGI receive -- so one request produced ~2 `http receive`
    spans per speech token: measured on an H20, 505 of them next to 19 real spans. They
    carry no information, bury the spans that do, and multiply Tempo's ingest for nothing.
    DISCONNECT_POLL_S cuts the count; this removes the rest, including the per-chunk
    `http send` spans that scale with utterance length.

    Done by defaulting the middleware's own kwarg rather than by re-instrumenting or by
    editing `app.user_middleware`:

    * `patch()` must stay the thing that instruments the app. It registers its
      request-logging middleware first on purpose, and on older instrumentation versions
      (which add OTel via `add_middleware`) instrumenting ahead of it flips the order and
      drops `traceID` from the `type=request` log line.
    * `opentelemetry-instrumentation-fastapi` >=0.50 does not use `add_middleware` at all
      -- it wraps `build_middleware_stack` and constructs `OpenTelemetryMiddleware`
      itself -- so there is no registered `Middleware` entry whose kwargs could be
      edited (verified: that approach patched 0 of them).

    Defaulting `__init__` covers both mechanisms. `exclude_spans` only exists in newer
    versions and an unknown kwarg would raise on every request, so it is feature-detected.
    """
    try:
        import functools
        import inspect
        from opentelemetry.instrumentation.asgi import OpenTelemetryMiddleware
    except ImportError:
        return
    try:
        if 'exclude_spans' not in inspect.signature(OpenTelemetryMiddleware.__init__).parameters:
            logging.info(
                'opentelemetry-instrumentation-asgi predates exclude_spans; '
                'keeping the per-message http receive/send spans'
            )
            return
        if getattr(OpenTelemetryMiddleware, '_tts_excludes_message_spans', False):
            return      # uvicorn --reload / a second patch() call
        original_init = OpenTelemetryMiddleware.__init__

        @functools.wraps(original_init)
        def _init(self, *args, **kwargs):
            # not setdefault: the fastapi instrumentation passes `exclude_spans=None`
            # explicitly, so the key is always present and a setdefault never fires.
            # Only an explicit non-empty choice by the caller wins over this default.
            if not kwargs.get('exclude_spans'):
                kwargs['exclude_spans'] = ['receive', 'send']
            return original_init(self, *args, **kwargs)

        OpenTelemetryMiddleware.__init__ = _init
        OpenTelemetryMiddleware._tts_excludes_message_spans = True
        logging.info('asgi per-message http receive/send spans suppressed')
    except Exception as e:
        # an observability tweak must never stop the app from booting
        logging.warning(f'could not suppress asgi message spans: {e}')


app = FastAPI()
app.add_middleware(metrics.MetricsMiddleware)

# The model (app/engine.py) and the voices (app/voices.py). The table is read at import so a bad VOICES_FILE stops
# the process before a GPU is touched; LoRAs and clips are loaded into the engine at startup.
engine = Engine()
VOICES = voice_table.read(VOICES_FILE, SPEAKERS)
if DEFAULT_SPEAKER not in VOICES:
    raise ValueError(f'DEFAULT_SPEAKER={DEFAULT_SPEAKER!r} is not a configured voice: {sorted(VOICES)}')
sr = OUTPUT_SAMPLE_RATE


@app.on_event('startup')
async def _start_engine():
    # The API answers /ready only once it can generate.
    loras = sum(1 for v in VOICES.values() if v.lora)
    await engine.start(
        VOXCPM_MODEL, VOXCPM_DEVICES, VOXCPM_MAX_NUM_SEQS, VOXCPM_MAX_BATCHED_TOKENS, VOXCPM_MAX_MODEL_LEN,
        VOXCPM_GPU_MEMORY_UTILIZATION, VOXCPM_INFERENCE_TIMESTEPS, VOXCPM_ENFORCE_EAGER,
        max(VOXCPM_MAX_LORAS, len({v.lora for v in VOICES.values() if v.lora})) if loras else VOXCPM_MAX_LORAS,
        VOXCPM_MAX_LORA_RANK)
    if engine.sample_rate not in (sr, 2 * sr):
        raise RuntimeError(f'the model writes {engine.sample_rate} Hz; OUTPUT_SAMPLE_RATE={sr} is not that or half of it')
    await voice_table.load(VOICES, engine)
    logging.info(f'voices: {sorted(VOICES)} (default {DEFAULT_SPEAKER}), output {sr} Hz')


@app.on_event('shutdown')
async def _stop_engine():
    await engine.stop()


if wan is not None:
    # wan registers its own /metrics here, before ours below, and would shadow it. Ours (app/metrics.py) already
    # carries wan's http_* series, so wan's goes to /metrics/wan unless METRICS_ENDPOINT says otherwise.
    wan.patch(app=app, metrics_endpoint=os.environ.get('METRICS_ENDPOINT', '/metrics/wan'))
    # Everything below is deliberately *after* patch(), which is what configures logging.
    logging.info(f'observability via {wan.__name__} {getattr(wan, "__version__", "?")}')
    if not TRACE_ASGI_MESSAGE_SPANS:
        _suppress_asgi_message_spans()
tracing.log_status()

# fasttext (language detection) is only used when a request sets normalize_malaysian=True. Optional, so the app
# still boots where a fasttext build is unavailable.
lang_model = None
try:
    import fasttext
    lang_model = fasttext.load_model(hf_hub_download(
        repo_id="mesolitica/fasttext-language-detection-bahasa-en", filename="fasttext.ftz"))
except Exception as e:
    logging.warning(f"fasttext unavailable; malaysian language detection disabled: {e}")
normalizer = load_normalizer()


class CallTexts:
    """The last few texts spoken under each `interleave_id` (in this process, forgotten after `ttl` seconds).

    What is left of interleaved generation: the old model was prompted with a call's earlier turns. VoxCPM2 is not
    (yet), but the normalizer still wants the call's language for a chunk that cannot tell its own
    (llm_normalizer.context_language), so the texts are kept."""

    def __init__(self, keep=5, ttl=600.0, cap=20000):
        self.keep, self.ttl, self.cap = keep, ttl, cap
        self.calls = collections.OrderedDict()            # id -> (last use, deque of (voice, text, ts))

    def get(self, key):
        hit = self.calls.get(key)
        if hit is None or time.time() - hit[0] > self.ttl:
            self.calls.pop(key, None)
            return []
        return list(hit[1])

    def add(self, key, voice, text):
        turns = collections.deque(self.get(key), maxlen=self.keep)
        turns.append((voice, text, time.time()))
        self.calls[key] = (time.time(), turns)
        self.calls.move_to_end(key)
        while len(self.calls) > self.cap:
            self.calls.popitem(last=False)

    def delete(self, key):
        return self.calls.pop(key, None) is not None


call_texts = CallTexts()


def as_spoken(s: str) -> str:
    """VoxCPM2 reads a leading "(...)" as a description of HOW to speak (voice design), not as words. A reply that
    opens with a bracket is words: drop the pair of brackets and keep what was inside."""
    m = re.match(r'^\s*[(（]([^()（）]*)[)）]\s*', s)
    if not m:
        return s
    inner, rest = m.group(1).strip(), s[m.end():]
    return (inner + (', ' if inner and rest else '') + rest).strip()


async def pcm_stream(text, voice, max_len, temperature, cfg_value, seed, kind='tts'):
    """Text -> int16 PCM chunks at the output rate, as the engine generates them."""
    span = tracing.start_span(f'{kind}.stream', attrs={
        'tts.voice': voice.name, 'tts.chars': len(text), 'tts.lora': voice.lora or '',
        'tts.prompted': voice.prompt_latents is not None, 'tts.max_len': max_len})
    half = Halve() if engine.sample_rate == 2 * sr else None
    t0 = time.perf_counter()
    first, samples, chunks, err = None, 0, 0, None
    gen = engine.generate(text, lora=voice.lora, prompt_latents=voice.prompt_latents, prompt_text=voice.prompt_text,
                          ref_latents=voice.ref_latents, max_len=max_len, temperature=temperature,
                          cfg_value=cfg_value, seed=seed)
    try:
        async for y in gen:
            if first is None:
                first = time.perf_counter() - t0
            if half is not None:
                y = half.process(y)
            if len(y):
                samples += len(y)
                chunks += 1
                yield float_to_pcm16(y)
        if half is not None:
            y = half.flush()
            if len(y):
                samples += len(y)
                yield float_to_pcm16(y)
    except EngineDead as e:
        err = e
        logging.error(f'engine died while generating: {e}')
    except asyncio.CancelledError:
        err = 'cancelled'
        raise
    except Exception as e:
        err = e
        logging.exception(f'generation failed: {e}')
    finally:
        await gen.aclose()                                # a client that hung up: cancel the sequence in the engine
        wall = time.perf_counter() - t0
        metrics.audio_seconds(samples / sr)
        tracing.end_span(span, attrs={
            'tts.first_chunk_s': first, 'tts.audio_s': samples / sr, 'tts.wall_s': wall, 'tts.chunks': chunks,
            'tts.error': str(err) if err else ''})
        logging.info(f'{kind}: {samples / sr:.2f} s audio in {wall:.2f} s, first chunk '
                     f'{"none" if first is None else f"{first * 1000:.0f} ms"}, voice {voice.name}'
                     + (f', ended early: {err}' if err else ''))


async def speak(text, voice, *, max_tokens, temperature, cfg_value, seed, speaking_rate, response_format, stream,
                stream_format, extra_headers=None, kind='tts'):
    func = pcm_stream(as_spoken(text), voice, max_tokens, temperature, cfg_value, seed, kind=kind)
    if speaking_rate != 1.0:
        func = time_stretch_pcm16(func, speaking_rate, sr)
    if FADE_IN_MS > 0:
        func = fade_in_pcm16(func, int(round(FADE_IN_MS * sr / 1000.0)))
    return await audio_response(func, response_format, stream, stream_format, extra_headers=extra_headers)


async def time_stretch_pcm16(gen, rate, sr):
    """Apply a speaking-rate change to a stream of int16 PCM chunks (see app/timestretch.py)."""
    ts = WSOLA(rate, sr)
    async for chunk in gen:
        b = float_to_pcm16(ts.process(pcm16_to_float(chunk)))
        if b:
            yield b
    tail = float_to_pcm16(ts.flush())
    if tail:
        yield tail


async def audio_response(func, response_format, stream, stream_format, extra_headers=None):
    """Wrap a PCM16 chunk generator in the response shape the request asked for: OpenAI SSE,
    streamed wav or pcm, or one buffered wav/pcm body."""
    stream_headers = {
        'Cache-Control': 'no-cache, no-store',
        'X-Accel-Buffering': 'no',
    }
    if extra_headers:
        stream_headers.update(extra_headers)

    # OpenAI-compatible SSE streaming (stream_format="sse"). The livekit
    # openai TTS plugin (>=1.x) requests this and parses speech.audio.delta /
    # speech.audio.done events; it cannot consume the raw audio/pcm stream.
    # Each delta carries base64(int16 PCM @ {sr}Hz mono) — exactly what the
    # plugin decodes and pushes (mime audio/pcm, sample_rate {sr}).
    if stream and stream_format == 'sse':
        async def sse_stream():
            try:
                async for chunk in func:
                    audio_b64 = base64.b64encode(chunk).decode('ascii')
                    evt = json.dumps({'type': 'speech.audio.delta', 'audio': audio_b64})
                    yield f'data: {evt}\n\n'
                    await asyncio.sleep(0)
            finally:
                done = json.dumps({
                    'type': 'speech.audio.done',
                    'usage': {'input_tokens': 0, 'output_tokens': 0},
                })
                yield f'data: {done}\n\n'
                yield 'data: [DONE]\n\n'
        return StreamingResponse(
            sse_stream(),
            media_type='text/event-stream',
            headers=stream_headers,
        )

    if stream:
        if response_format == 'wav':
            async def wav_stream():
                max_data = 0x7FFFFFFF - 36
                wav_header = struct.pack('<4sI4s', b'RIFF', max_data + 36, b'WAVE')
                wav_header += struct.pack('<4sIHHIIHH', b'fmt ', 16, 1, 1, sr, sr * 2, 2, 16)
                wav_header += struct.pack('<4sI', b'data', max_data)
                yield wav_header
                async for chunk in func:
                    yield chunk
            return StreamingResponse(wav_stream(), media_type="audio/wav", headers=stream_headers)
        else:
            stream_headers['X-Audio-Sample-Rate'] = str(sr)
            stream_headers['X-Audio-Channels'] = '1'
            stream_headers['X-Audio-Bit-Depth'] = '16'
            return StreamingResponse(func, media_type="audio/pcm", headers=stream_headers)
    else:
        ys = []
        async for y_ in func:
            ys.append(y_)
        merged_bytes = b"".join(ys)

        if response_format == 'wav':
            bio = io.BytesIO()
            with wave.open(bio, 'wb') as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(sr)
                w.writeframes(merged_bytes)

            wav_bytes = bio.getvalue()
            resp_headers = {
                "Content-Type": "audio/wav",
                "Accept-Ranges": "bytes",
                "Content-Length": str(len(wav_bytes)),
            }
            if extra_headers:
                resp_headers.update(extra_headers)
            return Response(content=wav_bytes, headers=resp_headers)

        else:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pcm")
            tmp.write(merged_bytes)
            tmp.close()
            return FileResponse(
                path=tmp.name,
                media_type=f"audio/L16; rate={sr}; channels=1",
                filename="merged_audio.pcm",
                headers=dict(extra_headers or {}),
            )


async def _no_audio():
    return
    yield b''


class NormalizeRequest(BaseModel):
    input: str = "Hello! How can I help you?"
    normalize_malaysian: bool = DEFAULT_NORMALIZE_MALAYSIAN
    # "rule" = the built-in rule-based pipeline below; "llm" = OpenAI-compatible LLM
    # normalizer (app/llm_normalizer.py), requires OPENAI_BASE_URL/OPENAI_MODEL_NAME.
    # In llm mode normalize_malaysian is ignored. Defaults come from
    # DEFAULT_NORMALIZER_MODE / DEFAULT_NORMALIZE_MALAYSIAN in the environment.
    mode: NormalizerMode = NormalizerMode(DEFAULT_NORMALIZER_MODE)
    # Extra instructions for the LLM normalizer (mode=llm only, ignored otherwise), appended
    # to its system prompt: context the text alone does not carry, e.g. "normalize this in
    # Malay" -- with no context the LLM read a bare "RM50" as "五十令吉". Bypasses
    # LLM_NORMALIZER_RULE_FIRST (the rules cannot read it); LLM_NORMALIZER_SKIP_PLAIN still
    # applies, as text with nothing to normalize stays as written whatever the prompt says.
    prompt: Optional[str] = Field(None, max_length=2000)


class TTSRequest(NormalizeRequest):
    voice: str = DEFAULT_SPEAKER
    model: str = MODEL_NAME
    # "tokens" was the old model's speech-token ids; VoxCPM2 has none, so it is refused with a 400.
    response_format: Literal["pcm", "wav", "tokens"] = "pcm"
    # "audio" = raw audio bytes (default); "sse" = OpenAI-style Server-Sent Events with base64 PCM deltas
    # (required by the livekit openai TTS plugin).
    stream_format: Literal["audio", "sse"] = "audio"
    temperature: float = VOXCPM_TEMPERATURE
    # upper bound on generated audio patches (0.16 s each)
    max_tokens: int = VOXCPM_MAX_TOKENS
    stream: bool = True
    # guidance of the diffusion decoder, and a seed for a repeatable take
    cfg_value: float = Field(VOXCPM_CFG_VALUE, ge=0.0, le=10.0)
    seed: Optional[int] = None
    # speaking rate: 1.0 = as generated, 1.3 = 30% faster, 0.8 = slower; pitch preserved (WSOLA time stretch on
    # the audio, app/timestretch.py). `speed` is accepted as an alias so OpenAI-compatible clients work as is.
    speaking_rate: float = Field(
        DEFAULT_SPEAKING_RATE, ge=MIN_RATE, le=MAX_RATE,
        validation_alias=AliasChoices('speaking_rate', 'speed'),
    )
    # The id an agent gives the chunks of one reply (aliases `request_id` / `context_id`, or the X-Interleave-Id /
    # X-Context-Id header). The normalizer uses the call's earlier texts for a chunk that cannot tell its own
    # language. The old model was also prompted with the earlier turns' audio; VoxCPM2 is not.
    interleave_id: Optional[str] = Field(
        None, max_length=256,
        validation_alias=AliasChoices('interleave_id', 'request_id', 'context_id'),
    )
    # Fields of the old model (an LM over codec tokens, a windowed decoder, a loudness stage). Accepted so existing
    # clients keep working; they change nothing.
    repetition_penalty: Optional[float] = None
    playback_speed: Optional[float] = None
    playback_overlap_speed: Optional[float] = None
    stream_normalize: Optional[bool] = None
    stream_normalize_carry: Optional[bool] = None
    max_retain_interleave: Optional[int] = None
    return_prompt: Optional[bool] = None

# pydantic does not validate defaults, so a bad env value would bypass the range above.
if not MIN_RATE <= DEFAULT_SPEAKING_RATE <= MAX_RATE:
    raise ValueError(
        f'DEFAULT_SPEAKING_RATE={DEFAULT_SPEAKING_RATE} must be within [{MIN_RATE}, {MAX_RATE}]'
    )

def _pre_normalize(s, spans=None):
    s = product_names(sanitize_markdown(s), spans)
    s = s.replace('\n', ' ')
    s = re.sub(r'[ ]+', ' ', s).strip()

    for k, v in before_replace_mapping.items():
        s = s.replace(k, v)
    return s


def _post_normalize(s):
    for k, v in replace_mapping.items():
        s = s.replace(k, v)

    s = re.sub(r'[ ]+', ' ', s).strip()
    if not s.endswith(('.', '。', '?', '？')):     # a question already ends its sentence
        s = s + '.'

    return s


def normalize_malaysian_text(s, normalize_malaysian=False):
    s = _pre_normalize(s)

    if normalize_malaysian:
        lang = lang_model.predict(s, k = 3)[0][0]
        normalize_in_english = 'english' in lang
        chinese_dominant = is_chinese_dominant(s)

        def replace_range(match):
            num1 = int(match.group(1))
            num2 = int(match.group(2))
            words1 = to_cardinal(num1, english=normalize_in_english)
            words2 = to_cardinal(num2, english=normalize_in_english)
            phrase = match.group(3)
            if normalize_in_english:
                to = 'to'
            else:
                to = 'hingga'
            return f"{words1} {to} {words2} {phrase}"

        s = expand_contractions(s)
        s, _protected_phones = protect_phone_numbers(s)
        s = pattern_range.sub(replace_range, s)
        s = restore_phone_numbers(s, _protected_phones)
        if not chinese_dominant:
            # letter/digit splitting is meant for Malay/English word-level tokenization; for Chinese
            # it would insert spaces inside glued tokens like "RM500" and break Chinese verbalization below.
            new_s = []
            for w in s.split():
                splitted = split_alpha_num(w).split()
                for i in range(len(splitted)):
                    if len(splitted[i]) == 1:
                        splitted[i] = splitted[i].upper()
                splitted = ' '.join(splitted)
                new_s.append(splitted)
            s = ' '.join(new_s)

        logging.info(f'out from internal normalizer: {s}')

        segments = re.split(r'(\S*[^\x00-\x7F]\S*)', s)
        normalized_parts = []
        for seg in segments:
            if re.search(r'[^\x00-\x7F]', seg):
                if CJK_RE.search(seg) and not KANA_RE.search(seg):
                    normalized_parts.append(normalize_chinese(seg))
                else:
                    normalized_parts.append(seg)
            elif seg.strip():
                leading_ws = seg[:len(seg) - len(seg.lstrip())]
                trailing_ws = seg[len(seg.rstrip()):]
                if chinese_dominant:
                    converted = normalize_chinese(seg.strip())
                    if converted != seg.strip():
                        normalized_parts.append(leading_ws + converted + trailing_ws)
                        continue
                result = normalizer.normalize(
                    seg.strip(),
                    normalize_hingga = False,
                    normalize_text = False,
                    normalize_word_rules = False,
                    normalize_cardinal = False,
                    normalize_ordinal = False,
                    normalize_time = True,
                    normalize_url = True,
                    normalize_email = True,
                    normalize_in_english=normalize_in_english,
                )
                normalized_parts.append(leading_ws + result['normalize'] + trailing_ws)
            else:
                normalized_parts.append(seg)
        s = ''.join(normalized_parts)

        logging.info(f'out from malaya normalizer: {s}')

        original_s = s
        s = apply_pronunciation_replacements(s)
        if s != original_s:
            logging.info(f'Pronunciation replacements applied: "{original_s}" -> "{s}"')

    return _post_normalize(s)


async def normalize_request_text(data, fallback_to_rule=False, context=()):
    """Dispatch on data.mode. llm mode keeps the same pre/post cleanup (markdown
    sanitization, replace mappings) around the LLM call. With fallback_to_rule
    (TTS path) an LLM failure degrades to the rule-based pipeline instead of
    failing the whole speech request. `context`: the texts of the call's earlier turns
    (interleave_context), for a chunk whose own words cannot tell its language."""
    with tracing.span('tts.normalize', attrs={
        'normalizer.mode': data.mode.value,
        'normalizer.malaysian': data.normalize_malaysian,
        'normalizer.chars_in': len(data.input),
    }) as sp:
        if data.mode == NormalizerMode.spoken:
            # rule-based replica of the LLM normalizer (app/spoken_normalizer): same pre/post
            # cleanup as the llm path, no network, microseconds.
            with tracing.span('normalize.spoken'):
                s = _post_normalize(spoken_normalize(_pre_normalize(data.input)))
            tracing.set_attributes(sp, {'normalizer.chars_out': len(s)})
            return s
        if data.mode == NormalizerMode.llm:
            if not (OPENAI_BASE_URL and OPENAI_MODEL_NAME):
                if not fallback_to_rule:
                    raise HTTPException(
                        status_code=400,
                        detail='mode="llm" requires OPENAI_BASE_URL and OPENAI_MODEL_NAME to be configured',
                    )
                # the fallback is the spoken normalizer, not the legacy rule pipeline: it is the
                # closer stand-in for what the LLM would have said (bench/normalizer_agreement.py)
                logging.warning('llm normalizer not configured, falling back to the spoken normalizer')
                tracing.set_attributes(sp, {'normalizer.fallback': 'unconfigured'})
                s = _post_normalize(spoken_normalize(_pre_normalize(data.input)))
                tracing.set_attributes(sp, {'normalizer.chars_out': len(s)})
                return s
            else:
                spans = []        # product names spelled out here; the LLM must keep them
                s = _pre_normalize(data.input, spans)
                if LLM_NORMALIZER_SKIP_PLAIN and not needs_normalization(s):
                    # Plain words only: the LLM would hand this back unchanged, so give
                    # the caller what that reply would have become and save the ~0.55 s
                    # round trip -- which sat entirely in front of the first audio byte.
                    logging.info('llm normalizer skipped: nothing to normalize')
                    s = _post_normalize(mail_words(s))   # an email already spelled out
                    tracing.set_attributes(sp, {'normalizer.llm_skipped': True,
                                                'normalizer.chars_out': len(s)})
                    return s
                prompt = (data.prompt or '').strip() or None
                if LLM_NORMALIZER_RULE_FIRST and prompt is None:
                    # with a prompt the LLM decides: the rules would ignore what it says
                    r = spoken_normalize(s)
                    if not has_unspoken(r):
                        # the rules read every number/symbol; nothing is left for the LLM
                        logging.info('llm normalizer skipped: spoken rules covered the text')
                        s = _post_normalize(r)
                        tracing.set_attributes(sp, {'normalizer.llm_skipped': 'rule_first',
                                                    'normalizer.chars_out': len(s)})
                        return s
                try:
                    # its own span: an unreachable/slow LLM endpoint is a common cause of
                    # a TTS request that looks stalled before a single token is generated.
                    with tracing.span('normalize.llm', attrs={
                        'llm.model': OPENAI_MODEL_NAME,
                        'llm.url': OPENAI_BASE_URL,
                        'llm.timeout_s': OPENAI_TIMEOUT,
                        'llm.prompt_chars': len(prompt or ''),
                    }):
                        s = await llm_normalize(s, prompt=prompt, keep=spans, context=context)
                    logging.info(f'out from llm normalizer: {s}'
                                 + (f' (prompt: {prompt!r})' if prompt else ''))
                    s = _post_normalize(s)
                    tracing.set_attributes(sp, {'normalizer.chars_out': len(s)})
                    return s
                except LLMNormalizerError as e:
                    if not fallback_to_rule:
                        raise HTTPException(status_code=502, detail=f'llm normalizer failed: {e}')
                    logging.warning(f'llm normalizer failed, falling back to the spoken normalizer: {e}')
                    tracing.set_attributes(sp, {'normalizer.fallback': 'error'})
                    # a chunk that cannot tell its language takes the call's, as it did for the LLM
                    s = _post_normalize(mail_words(spoken_normalize(s, fallback_language(s, context))))
                    tracing.set_attributes(sp, {'normalizer.chars_out': len(s)})
                    return s
        with tracing.span('normalize.rule'):
            s = normalize_malaysian_text(data.input, normalize_malaysian=data.normalize_malaysian)
        tracing.set_attributes(sp, {'normalizer.chars_out': len(s)})
        return s


@app.post('/v1/audio/normalize')
async def normalize_text(data: NormalizeRequest):
    s = await normalize_request_text(data)
    return {'output': s, 'mode': data.mode}


@app.get('/')
async def root():
    """Which build this is: VERSION (a commit sha), or "unknown" when the deployment did not set it."""
    return {'version': VERSION or 'unknown'}


@app.get('/health')
async def health():
    """Liveness: 503 only when this process cannot serve again without a restart (the engine's worker died)."""
    if engine.dead:
        return JSONResponse({'status': 'engine dead'}, status_code=503)
    return {'status': 'ok'}


@app.get('/ready')
async def ready():
    """Readiness: 503 while the engine loads and while draining (DRAIN_FLAG exists: a preStop hook creates it), so
    the Service stops sending new requests while the ones in flight finish."""
    if metrics.draining():
        return JSONResponse({'status': 'draining'}, status_code=503)
    if not engine.ready or engine.dead:
        return JSONResponse({'status': 'engine dead' if engine.dead else 'loading'}, status_code=503)
    return {'status': 'ready'}


@app.get('/metrics')
async def prometheus_metrics():
    own = metrics.render()
    if own is None:
        raise HTTPException(status_code=404, detail='prometheus_client is not installed')
    return Response(own, media_type='text/plain; version=0.0.4; charset=utf-8')


@app.get('/v1/audio/speaker')
async def speaker():
    return sorted(VOICES)


@app.get('/v1/audio/interleave/{interleave_id}')
async def get_interleave(interleave_id: str):
    """The texts kept for an id (see CallTexts)."""
    turns = call_texts.get(interleave_id)
    return {'interleave_id': interleave_id,
            'turns': [{'voice': v, 'text': t, 'tokens': 0, 'ts': ts} for v, t, ts in turns],
            'tokens': 0, 'max_retain': call_texts.keep, 'max_tokens': 0, 'ttl_s': call_texts.ttl}


@app.delete('/v1/audio/interleave/{interleave_id}')
async def delete_interleave(interleave_id: str):
    return {'interleave_id': interleave_id, 'deleted': call_texts.delete(interleave_id)}


def require_engine():
    if engine.dead:
        raise HTTPException(status_code=503, detail='the engine is dead; this process needs a restart')
    if not engine.ready:
        raise HTTPException(status_code=503, detail='the model is still loading')


@app.post('/v1/audio/speech')
async def tts_stream(data: TTSRequest, request: Request = None):
    if data.response_format == 'tokens':
        raise HTTPException(status_code=400, detail='response_format="tokens" belonged to the codec-token model; '
                                                     'VoxCPM2 has no speech tokens. Use "pcm" or "wav".')
    require_engine()
    try:
        voice = voice_table.pick(VOICES, data.voice, DEFAULT_SPEAKER, UNKNOWN_VOICE)
    except KeyError:
        raise HTTPException(status_code=400, detail=f'unknown voice {data.voice!r}; known: {sorted(VOICES)}')
    # body field first; the header is for clients that cannot add body fields
    call = data.interleave_id or (
        request.headers.get('x-interleave-id') or request.headers.get('x-context-id')
        if request is not None else None
    )
    context = tuple(t for _, t, _ in call_texts.get(call)) if call and data.mode == NormalizerMode.llm else ()
    s = await normalize_request_text(data, fallback_to_rule=True, context=context)
    logging.info(f'normalized: {s}')
    if not re.search(r'\w', s):
        # Nothing left to say, e.g. a chunk that was only an agent's tool call: sanitizing leaves "" and
        # _post_normalize a ".". An empty response in the shape asked for; the model is not called.
        return await audio_response(_no_audio(), data.response_format, data.stream, data.stream_format)
    headers = None
    if call:
        headers = {'X-Interleave-Id': call, 'X-Interleave-Turns': str(len(call_texts.get(call)))}
        call_texts.add(call, voice.name, s)
    return await speak(
        s, voice, max_tokens=data.max_tokens, temperature=data.temperature, cfg_value=data.cfg_value,
        seed=data.seed, speaking_rate=data.speaking_rate, response_format=data.response_format,
        stream=data.stream, stream_format=data.stream_format, extra_headers=headers)


@app.post('/v1/audio/vc')
async def vc_stream(
    reference_audio: bytes = File(..., description="Reference audio"),
    reference_text: str = Form(..., description="Reference text"),
    generate_text: str = Form(..., description="Text to generate"),
    model: str = Form(default=MODEL_NAME, description="Model name"),
    response_format: str = Form(default="pcm", description="Response format: pcm or wav"),
    temperature: float = Form(default=VOXCPM_TEMPERATURE, description="Temperature"),
    repetition_penalty: Optional[float] = Form(default=None, description="Ignored (old model)"),
    max_tokens: int = Form(default=VOXCPM_MAX_TOKENS, description="Max audio patches (0.16 s each)"),
    stream: bool = Form(default=True, description="Stream response"),
    playback_speed: Optional[float] = Form(default=None, description="Ignored (old model)"),
    playback_overlap_speed: Optional[float] = Form(default=None, description="Ignored (old model)"),
    speaking_rate: float = Form(default=DEFAULT_SPEAKING_RATE, ge=MIN_RATE, le=MAX_RATE,
                                description="Speaking rate (1.0 = as generated, 1.3 = faster), pitch preserved"),
    cfg_value: float = Form(default=VOXCPM_CFG_VALUE, ge=0.0, le=10.0, description="Guidance of the decoder"),
    request: Request = None
):
    """Speak `generate_text` in the voice of the reference clip: the clip and its transcript are the prompt the
    model continues from, and the clip is also its timbre reference. The base model does this, no LoRA."""
    require_engine()
    reference_text = sanitize_markdown(reference_text)
    generate_text = sanitize_markdown(generate_text)
    with tracing.span('vc.encode_reference', attrs={'audio.bytes': len(reference_audio)}):
        try:
            latents = await engine.encode(reference_audio, 'wav')
        except EngineDead:
            raise
        except Exception as e:
            raise HTTPException(status_code=400, detail=f'could not read the reference audio: {e}')
    voice = voice_table.Voice(name='reference', prompt_text=reference_text, prompt_latents=latents, ref_latents=latents)
    return await speak(
        generate_text, voice, max_tokens=max_tokens, temperature=temperature, cfg_value=cfg_value, seed=None,
        speaking_rate=speaking_rate, response_format=response_format, stream=stream, stream_format='audio',
        kind='vc')


if len(SENTRY_DSN):
    @app.get("/sentry-debug")
    async def trigger_error():
        division_by_zero = 1 / 0
