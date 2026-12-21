from app.env import *

import torch

torch._dynamo.config.recompile_limit = 128
torch.set_float32_matmul_precision('high')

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
from tqdm import tqdm
from torch.nn.utils.rnn import pad_sequence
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
from app.fade import fade_in_pcm16
from app import lm_inprocess  # LM_BACKEND=inprocess only; imports vllm lazily
from app import lm_native  # LM_BACKEND=native only; imports torch/flashinfer lazily
lm_local = lm_native if LM_BACKEND == 'native' else lm_inprocess  # the in-process LM, when there is one
from app import speech_tokens  # response_format=tokens
from app.interleave import (
    make_store, RequestInterleave, build_prompt, fit_interleave, select_voice,
    seconds_to_tokens, total_tokens,
)
import torch.cuda as cuda
import contextlib
import uuid
import bisect
import threading
import queue as thread_queue
import concurrent.futures
import soundfile as sf
import numpy as np
import aiohttp
# Optional heavy front-end deps: only needed for text->LM generation / VC. In DUMMY_TOKENS
# mode (canned tokens) or on a bare NPU box these may be absent; degrade gracefully.
try:
    import librosa
except Exception:
    librosa = None
try:
    import sentry_sdk
except Exception:
    sentry_sdk = None
try:
    import wan
except Exception:
    try:
        # pre-rename package name; a venv provisioned before the repo became `wan` still
        # has this one, and the try/except above would otherwise silently drop JSON
        # logging and tracing on that box rather than fail loudly.
        import fastapi_loki_tempo as wan
    except Exception:
        wan = None
from app.rules import *
from app.wrapper import CUDAGraphsWrapper
from app.batching import group_by_length
from app.timestretch import WSOLA, float_to_pcm16, pcm16_to_float, MIN_RATE, MAX_RATE
from app.neucodec import NeuCodec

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


@app.on_event('startup')
async def _load_inprocess_lm():
    # LM_BACKEND=inprocess: load the engine before the first request, so the API only
    # answers (and bench/serve_inprocess.py only reports it up) once it can generate.
    if LM_BACKEND in ('inprocess', 'native'):
        await lm_local.get_engine()


if wan is not None:
    # wan registers its own /metrics here, before ours below, and would shadow it. Ours (app/metrics.py) already
    # carries wan's http_* series (same registry, or the same multiprocess dir) and, on a fused front end, the core's
    # (component=core), so wan's goes to /metrics/wan unless METRICS_ENDPOINT says otherwise.
    wan.patch(app=app, metrics_endpoint=os.environ.get('METRICS_ENDPOINT', '/metrics/wan'))
    # Everything below is deliberately *after* patch(), which is what configures logging:
    # an info() before it goes to an unconfigured root logger and is dropped. Also fine
    # for the middleware tweak -- Starlette does not build the middleware stack (and so
    # does not construct the OTel middleware) until the first request.
    logging.info(f'observability via {wan.__name__} {getattr(wan, "__version__", "?")}')
    if not TRACE_ASGI_MESSAGE_SPANS:
        _suppress_asgi_message_spans()
# Likewise deferred until logging exists, so "spans are off because nothing collects
# them" is actually visible instead of being swallowed by the unconfigured root logger.
tracing.log_status()

# Interleaved generation (`interleave_id` on /v1/audio/speech), shared across worker
# processes -- see app/interleave.py for the why and the prompt format.
INTERLEAVE_MAX_TOKENS = seconds_to_tokens(INTERLEAVE_MAX_S)
try:
    interleave_store = make_store(
        INTERLEAVE_STORE, INTERLEAVE_STORE_DIR, INTERLEAVE_TTL_S,
        INTERLEAVE_MAX_TOKENS, MAX_RETAIN_INTERLEAVE,
    )
except Exception as e:
    # an unwritable store directory (read-only rootfs, no /dev/shm) disables an optional
    # feature -- it must never stop the API from starting.
    logging.warning(f'interleave: store unavailable ({e}); interleave_id will be ignored')
    interleave_store = None
if interleave_store is None:
    logging.info('interleave: off -- interleave_id is ignored')
else:
    logging.info(
        f'interleave: {INTERLEAVE_STORE} store'
        f'{" at " + interleave_store.directory if hasattr(interleave_store, "directory") else ""}, '
        f'retains {MAX_RETAIN_INTERLEAVE or "unlimited"} turns / {INTERLEAVE_MAX_S:g}s '
        f'({INTERLEAVE_MAX_TOKENS} speech tokens) per id, '
        f'ttl {INTERLEAVE_TTL_S:g}s, LM window {LM_MAX_MODEL_LEN}'
    )

torch.set_grad_enabled(False)

if CODEC_URL:
    device = "cpu"          # a front end: the core does every GPU thing
elif DEVICE:
    device = DEVICE
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

# Accelerator helper module: torch.cuda / torch.npu / None. CUDA graphs and CUDA/NPU
# streams are only used when this is not None; on cpu the decode falls back to eager.
# ⚠ Keyed on the device TYPE: DEVICE=cuda:1 used to miss `device == "cuda"`, leave `dev`
# unset and send the decode down the cpu path with the codec on the GPU -- every request then
# died in the quantizer ("cuda:1 and cpu"). An index also becomes the CURRENT device, so the
# streams and CUDA graphs below are created on the codec's GPU, not on GPU 0.
device_type = device.split(":", 1)[0]
if device_type == "cuda":
    dev = torch.cuda
    if ":" in device:
        torch.cuda.set_device(device)
elif device_type == "npu":
    import torch_npu  # noqa: F401  registers the 'npu' device backend
    dev = torch.npu
    if ":" in device:
        torch.npu.set_device(device)
else:
    logging.warning("No CUDA/NPU device selected, will run using CPU.")
    dev = None
logging.info(f"decode device: {device}")

# Language detection + text normalization are only needed when generating from text via
# the LM. In DUMMY_TOKENS mode we replay canned speech tokens, so skip them (and fasttext).
lang_model = None
normalizer = None
if not DUMMY_TOKENS_FILE:
    # fasttext (language detection) is only used when a request sets normalize_malaysian=True.
    # Make it optional so the app still boots where a fasttext build is unavailable (e.g. NPU);
    # requests with normalize_malaysian=False are unaffected.
    try:
        import fasttext
        filename = hf_hub_download(
            repo_id="mesolitica/fasttext-language-detection-bahasa-en",
            filename="fasttext.ftz",
        )
        lang_model = fasttext.load_model(filename)
    except Exception as e:
        logging.warning(f"fasttext unavailable; malaysian language detection disabled: {e}")
    normalizer = load_normalizer()

# Canned speech tokens replayed in DUMMY_TOKENS mode (extracted from a reference audio).
DUMMY_TOKENS = ""
if DUMMY_TOKENS_FILE:
    with open(DUMMY_TOKENS_FILE) as f:
        DUMMY_TOKENS = f.read().strip()
    _n_dummy = len(re.findall(r's_(\d+)', DUMMY_TOKENS))
    logging.info(f"DUMMY_TOKENS mode: replaying {_n_dummy} tokens from {DUMMY_TOKENS_FILE}")

logging.info('loading audio encoder')

codec = None if CODEC_URL else NeuCodec.from_pretrained("neuphonic/neucodec").eval().to(device)
codebook_size = 50
sr = 24000
TOKEN_RE = re.compile(r'<\|s_(\d+)\|>')

logging.info('done load audio encoder')

# CODEC_DECODER: another backbone for NeuCodec's decoder (app/tiny_decoder.py), loaded before any CUDA graph is
# captured so every graph holds the new weights. Codebook, fc_post_a and the inverse STFT stay NeuCodec's.
if CODEC_DECODER and codec is not None:
    from app.tiny_decoder import load_decoder
    load_decoder(codec, CODEC_DECODER, repo=CODEC_DECODER_REPO)
    logging.info(f'codec decoder: {CODEC_DECODER} {codec.tiny_decoder}')

# VC_ENCODER: a distilled encoder for the /v1/audio/vc reference clip (app/tiny_encoder.py). It writes NeuCodec's
# own codes; the decoder and everything on the TTS path are untouched.
tiny_encoder = None
if VC_ENCODER and codec is not None:
    from app.tiny_encoder import load_tiny_encoder
    tiny_encoder, _tiny_info = load_tiny_encoder(
        VC_ENCODER, codec, device, bf16=VC_ENCODER_BF16, free_teacher=VC_ENCODER_FREE_TEACHER,
        repo=VC_ENCODER_REPO,
    )
    logging.info(f'VC encoder: {VC_ENCODER} {_tiny_info}')

# Streams are only used by the dynamic-batching path (DYNAMIC_BATCHING=true). Guard so a
# non-CUDA box (e.g. Ascend NPU with dev=torch.npu, or plain CPU) does not crash at import.
if dev is not None:
    h2d_stream = dev.Stream()
    # CODEC_STREAM_PRIORITY: CUDA priority of the codec's stream (lower = higher; CUDA allows 0 down to about -5).
    # With the LM in this process (LM_BACKEND=native) the two share the GPU, and a decode is ~600 small kernels in a
    # chain: at default priority each one queued behind the LM's kernels, ~7 ms a decode instead of ~2. The codec
    # gates every stream's next audio while the LM has slack, so it goes first.
    compute_stream = dev.Stream(priority=CODEC_STREAM_PRIORITY) if device_type == 'cuda' else dev.Stream()
else:
    h2d_stream = compute_stream = None

def fn(padded_token):
    return codec.decode_code(padded_token.unsqueeze(1))

buckets = {}
# One memory pool for every codec graph (see CUDAGraphsWrapper.wrap): the compute thread replays them one at a time.
codec_graph_pool = torch.cuda.graph_pool_handle() if (device_type == 'cuda' and CUDA_GRAPH_SHARED_POOL) else None
# Optional instrumentation: which (B,T) decode shapes actually occur, and how many reach a
# captured graph. Off by default -- it is a dict update on the GIL-bound compute path.
DECODE_SHAPE_STATS = os.environ.get('DECODE_SHAPE_STATS', 'false').lower() == 'true'
_shape_stats = __import__('collections').Counter()
BUCKET_TOKENS = [int(codebook_size * i) for i in CUDA_GRAPH_BATCH]
BUCKET_TOKENS = sorted(BUCKET_TOKENS)
# Graphs are now captured LAZILY, on the exact shape a decode actually asks for.
# Fixed buckets could only be used by rounding a decode up and padding the difference,
# and that padding is right-context a non-causal decoder mixes into the audio we keep
# (see `_batch_one`). Measured: with buckets configured, ZERO of 150 real decodes landed
# on one, because the stitcher's window schedule produces lengths like 47/121/269, not
# multiples of 50 -- so the pre-captured graphs cost memory and bought nothing while the
# padding they required corrupted the output. The real shapes are few and repeat (3 of
# them were 65% of decodes), which is exactly what a lazy cache is good at.
CUDA_GRAPH_LAZY = os.environ.get('CUDA_GRAPH_LAZY', 'true').lower() == 'true'
CUDA_GRAPH_MAX_SHAPES = int(os.environ.get('CUDA_GRAPH_MAX_SHAPES', '64'))

if len(BUCKET_TOKENS) and device_type == "cuda" and not CUDA_GRAPH_LAZY:
    if TORCH_COMPILE:
        logging.info("warming up with torch compile")
    else:
        logging.info("warming up with cuda graphs")

    for B in tqdm(BUCKET_BATCHES):
        for T in BUCKET_TOKENS:
            input = torch.zeros((B, T), dtype=torch.long, device=device)
            if TORCH_COMPILE:
                l = lambda x: fn(x)
                l = torch.compile(l)
                for _ in range(3):
                    l(input)
                fn_with_graph = l
            else:
                fn_with_graph = CUDAGraphsWrapper.wrap(fn, [input], stream=compute_stream)
            buckets[(B, T)] = fn_with_graph

    logging.info(f'keys: {buckets.keys()}')

if CUDA_GRAPH_PREWARM and device_type == "cuda" and CUDA_GRAPH_LAZY and not TORCH_COMPILE:
    _t = time.time()
    for T in CUDA_GRAPH_PREWARM:
        for B in BUCKET_BATCHES:
            probe = torch.zeros((B, T), dtype=torch.long, device=device)
            buckets[(B, T)] = CUDAGraphsWrapper.wrap(fn, [probe], stream=compute_stream, pool=codec_graph_pool)
    logging.warning(f'prewarmed {len(buckets)} codec CUDA graphs (lengths {CUDA_GRAPH_PREWARM} x batch 1..'
                    f'{max(BUCKET_BATCHES)}) in {time.time() - _t:.1f} s')

compute_queue = thread_queue.Queue()
batch_queue = thread_queue.Queue()
dynamic_batch_queue = asyncio.Queue()

vc_compute_queue = thread_queue.Queue()
vc_batch_queue = thread_queue.Queue()
vc_dynamic_batch_queue = asyncio.Queue()

def thread_safe_set_result(loop, future, value):
    def _safe_set():
        if not future.done():
            future.set_result(value)
    loop.call_soon_threadsafe(_safe_set)

def make_pinned_batch(tokens, target_T, dtype=torch.long):
    B = len(tokens)
    pinned = torch.empty((B, target_T), dtype=dtype)
    if dev is not None:
        # pinned host memory enables the async H2D copy; without an accelerator
        # pin_memory() raises "Cannot access accelerator device".
        pinned = pinned.pin_memory()
    pinned.fill_(0)

    for i, t in enumerate(tokens):
        n = len(t)
        if isinstance(t, torch.Tensor):
            pinned[i, :n].copy_(t)
        else:
            pinned[i, :n] = torch.tensor(t, dtype=dtype)
    return pinned

def choose_bucket_len(max_len):
    """DEPRECATED -- kept only so an old config/import does not break.

    Rounding a decode up to a CUDA-graph bucket and padding the difference is what made
    the codec produce different audio with graphs on than with them off; see
    `_batch_one`. Nothing on the decode path calls this any more.
    """
    idx = bisect.bisect_left(BUCKET_TOKENS, max_len)
    if idx < len(BUCKET_TOKENS):
        return BUCKET_TOKENS[idx]
    return max_len

def thread_safe_set_exception(loop, futures, exc):
    for fut in futures:
        def _safe_set_exc(f=fut, ex=exc):
            if not f.done():
                f.set_exception(ex)
        loop.call_soon_threadsafe(_safe_set_exc)

# --- tracing of the batching stages ----------------------------------------------
# A batch is built from N different requests, so the worker threads cannot use the
# ambient span context: each item carries its own `meta` (tracing.stage_meta) holding
# that request's parent context plus the timestamp of the previous hop. Stages are
# recorded after the fact with explicit start/end times -- a stage that crosses a
# thread boundary and a queue cannot be a live `with` block. Every call site guards on
# `tracing.enabled` so nothing below runs, or is even iterated, when tracing is off.

def _trace_batch_stage(metas, t_end, batch_size, padded_shape):
    """Batch formed -> H2D copy issued (the batch thread), per request."""
    for meta in metas:
        if meta is None:
            continue
        tracing.record_span(
            'codec.batch_prep', meta.get('t_batched'), t_end, parent=meta['ctx'],
            attrs={
                'batch.size': batch_size,
                'batch.padded_tokens': int(padded_shape[1]),
            },
        )
        meta['t_h2d'] = t_end

def _trace_compute_stage(metas, t_start, t_end, padded_shape, cuda_graph):
    """H2D issued -> compute start -> decode done (the compute thread), per request."""
    for meta in metas:
        if meta is None:
            continue
        tracing.record_span(
            'codec.compute_wait', meta.get('t_h2d'), t_start, parent=meta['ctx'],
        )
        tracing.record_span(
            'codec.gpu_decode', t_start, t_end, parent=meta['ctx'],
            attrs={
                'batch.size': int(padded_shape[0]),
                'batch.padded_tokens': int(padded_shape[1]),
                'codec.cuda_graph': cuda_graph,
                'codec.device': device,
            },
        )

CODEC_PROFILE = os.environ.get('CODEC_PROFILE', '') == '1'
_codec_prof = {'n': 0, 'rows': 0, 'tokens': 0, 'busy': 0.0, 't0': time.perf_counter(), 'wait': 0.0}


def _codec_profile(rows, tokens, busy, wait):
    """CODEC_PROFILE=1: every 2 s, decodes/s, rows and tokens per decode, compute-thread busy share, queue wait."""
    p = _codec_prof
    p['n'] += 1; p['rows'] += rows; p['tokens'] += tokens; p['busy'] += busy; p['wait'] += wait
    now = time.perf_counter()
    if now - p['t0'] >= 2.0:
        dt, n = now - p['t0'], p['n']
        print(f"codec: {n / dt:.0f} decodes/s, {p['rows'] / n:.2f} rows and {p['tokens'] / n:.0f} tokens per decode,"
              f" {p['tokens'] / dt / codebook_size:.0f} audio-s decoded/s, compute thread busy {100 * p['busy'] / dt:.0f}%,"
              f" {1e3 * p['busy'] / n:.2f} ms per decode, queue wait {1e3 * p['wait'] / n:.2f} ms", flush=True)
        _codec_prof.update(n=0, rows=0, tokens=0, busy=0.0, wait=0.0, t0=now)


def _merge_by_length(items, cap):
    """Merge queued decode batches of the SAME token length into batches of up to `cap` rows. Exact lengths, so
    nothing is padded (see _batch_one for why padding is wrong). The batch collector only groups what arrives within
    MICROSLEEP of each other, so under load the compute thread used to find dozens of one-row batches waiting, most
    of them one of the few window lengths, and ran them one by one: 1.00 rows per decode, the thread 98% busy, ~0.4 s
    of queueing. Merged, the same work is a handful of multi-row decodes."""
    groups = {}
    out = []
    for it in items:
        T = it[1].shape[1]
        if T == 0:
            out.append(it)
            continue
        groups.setdefault(T, []).append(it)
    for T, its in groups.items():
        while its:
            take, rows = [], 0
            while its and (not take or rows + its[0][1].shape[0] <= cap):
                rows += its[0][1].shape[0]
                take.append(its.pop(0))
            if len(take) == 1:
                out.append(take[0])
                continue
            merged = torch.cat([t[1] for t in take])
            merged._t_enq = min(getattr(t[1], '_t_enq', time.perf_counter()) for t in take)
            out.append((take[0][0], merged, [n for t in take for n in t[2]],
                        [f for t in take for f in t[3]], [m for t in take for m in t[4]]))
    return out


from app.codec_masked import decode_masked
masked_graphs = {}


def _pow2_at_least(n, cap):
    b = 1
    while b < n:
        b *= 2
    return min(b, cap)


def _group_masked(rows):
    """rows: (codes_row, n, future, meta). Longest first; a row joins the open group while the group has room and the
    row is at least half the group's padded length, so short rows are not padded to long ones."""
    rows = sorted(rows, key=lambda r: -r[1])
    groups, cur, tp = [], [], 0
    for r in rows:
        if cur and (len(cur) >= CODEC_MASKED_MAX_ROWS or r[1] * 2 < tp):
            groups.append((cur, tp))
            cur = []
        if not cur:
            tp = -(-r[1] // CODEC_PAD_TO) * CODEC_PAD_TO
        cur.append(r)
    if cur:
        groups.append((cur, tp))
    return groups


def _masked_graph(Bp, Tp):
    g = masked_graphs.get((Bp, Tp))
    if g is None:
        probe_c = torch.zeros((Bp, Tp), dtype=torch.long, device=device)
        probe_l = torch.full((Bp,), Tp, dtype=torch.long, device=device)
        g = masked_graphs[(Bp, Tp)] = CUDAGraphsWrapper.wrap(
            lambda c, l: decode_masked(codec, c, l), [probe_c, probe_l], stream=compute_stream, pool=codec_graph_pool)
    return g


_pinned_out = {}


def _readback(t: torch.Tensor) -> torch.Tensor:
    """t (on the compute stream) to host through a pinned buffer and an event, not `t.cpu()`. `.cpu()` into pageable
    memory is a synchronous copy that serialises with the other threads' CUDA calls: with the LM engine in this
    process, its async copies and event records each waited ~0.8 ms per step behind it. Returns a view of a reused
    buffer: copy what you keep before the next call."""
    buf = _pinned_out.get(t.shape)
    if buf is None:
        buf = _pinned_out[t.shape] = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
    buf.copy_(t, non_blocking=True)
    ev = torch.cuda.Event()
    ev.record(compute_stream)
    ev.synchronize()
    return buf


def _compute_masked(loop, items):
    """CODEC_MASKED_BATCH: every queued decode, whatever its length, in a few padded batches."""
    t0 = time.perf_counter()
    t_enq = min(getattr(it[1], '_t_enq', t0) for it in items)
    rows = []
    for uuid_str, tok, lens_, futures, metas in items:
        for i, fut in enumerate(futures):
            rows.append((tok[i], int(lens_[i]), fut))
    for grp, tp in _group_masked(rows):
        try:
            bp = _pow2_at_least(len(grp), CODEC_MASKED_MAX_ROWS)
            with torch.no_grad(), dev.stream(compute_stream):
                compute_stream.wait_stream(h2d_stream)
                codes = torch.zeros((bp, tp), dtype=torch.long, device=device)
                for i, r in enumerate(grp):
                    codes[i, :r[1]] = r[0][:r[1]]
                lens_h = _pinned_out.get(('lens', bp))
                if lens_h is None:
                    lens_h = _pinned_out[('lens', bp)] = torch.empty(bp, dtype=torch.long, pin_memory=True)
                lens_h.numpy()[:] = [r[1] for r in grp] + [1] * (bp - len(grp))
                lens = lens_h.to(device, non_blocking=True)
                ys = _readback(_masked_graph(bp, tp)(codes, lens))
            metrics.codec_batch(len(grp), sum(r[1] for r in grp), time.perf_counter() - t0, t0 - t_enq)
            if CODEC_PROFILE:
                _codec_profile(len(grp), sum(r[1] for r in grp), time.perf_counter() - t0, t0 - t_enq)
            t0 = time.perf_counter()
            for i, r in enumerate(grp):
                thread_safe_set_result(loop, r[2], ys[i:i + 1, :, :r[1] * 480].clone())
        except Exception as e:
            logging.exception(f'masked codec batch failed: {e}')
            thread_safe_set_exception(loop, [r[2] for r in grp], e)


def compute_thread_fn(loop):
    while True:
        items = [compute_queue.get()]
        while True:                      # everything else already waiting, merged by length (CODEC_MERGE)
            try:
                items.append(compute_queue.get_nowait())
            except thread_queue.Empty:
                break
        if CODEC_MASKED_BATCH and dev is not None:
            _compute_masked(loop, [it for it in items if it[1].shape[1] > 0])
            for it in items:
                if it[1].shape[1] == 0:
                    _compute_item(loop, it)
            continue
        if CODEC_MERGE and len(items) > 1:
            try:
                with dev.stream(compute_stream) if dev is not None else contextlib.nullcontext():
                    if dev is not None:
                        compute_stream.wait_stream(h2d_stream)
                    items = _merge_by_length(items, MAX_BATCH_SIZE)
            except Exception as e:      # merging is an optimisation: never fail a decode over it
                logging.exception(f'codec merge failed, decoding unmerged: {e}')
        for item in items:
            _compute_item(loop, item)


def _compute_item(loop, item):
        try:
            _compute_one(loop, item)
        except Exception as e:
            # An unhandled exception here used to kill the thread outright. The process
            # stayed up, compute_queue was never drained again, and every subsequent
            # decode hung forever on its future with nothing logged. Fail the batch,
            # log it, keep the worker alive.
            logging.exception(f'{item[0]}, compute_thread_fn failed: {e}')
            thread_safe_set_exception(loop, item[3], e)

def _compute_one(loop, item):
        uuid_str, padded_token, padded_token_len, futures, metas = item
        logging.debug(f'{uuid_str}, enter compute_thread_fn')
        t_compute = tracing.now_ns()
        _pt0 = time.perf_counter()
        shapes = padded_token.shape

        if shapes[1] == 0:
            logging.warning(f'{uuid_str}, skipping empty token batch with shape {shapes}')
            empty = torch.zeros((shapes[0], 1, 0), dtype=torch.float32)
            for i, fut in enumerate(futures):
                thread_safe_set_result(loop, fut, empty[i:i+1])
            return

        cuda_graph = shapes in buckets
        if (not cuda_graph and CUDA_GRAPH_LAZY and dev is not None
                and not TORCH_COMPILE and len(buckets) < CUDA_GRAPH_MAX_SHAPES):
            # First time we see this exact shape: capture a graph for it and keep it.
            # `wrap` synchronizes before capturing, and this thread is the only one
            # touching the compute stream, so nothing else can be mid-replay. A failure
            # here must fall back to eager, never fail the request.
            try:
                probe = torch.zeros(tuple(shapes), dtype=padded_token.dtype, device=device)
                buckets[tuple(shapes)] = CUDAGraphsWrapper.wrap(
                    fn, [probe], stream=compute_stream, pool=codec_graph_pool)
                cuda_graph = True
                logging.info('captured a CUDA graph for shape %s (%d cached)',
                             tuple(shapes), len(buckets))
            except Exception as e:  # noqa: BLE001
                logging.warning('CUDA graph capture failed for %s, using eager: %s',
                                tuple(shapes), e)
        if DECODE_SHAPE_STATS:
            _shape_stats[(shapes[0], shapes[1], cuda_graph)] += 1
            _shape_stats['n'] += 1
            if _shape_stats['n'] % 50 == 0:
                keys = [k for k in _shape_stats if isinstance(k, tuple)]
                tot = sum(_shape_stats[k] for k in keys)
                hit = sum(_shape_stats[k] for k in keys if k[2])
                top = sorted(((_shape_stats[k], k[0], k[1]) for k in keys), reverse=True)[:6]
                miss = sorted(((_shape_stats[k], k[0], k[1]) for k in keys if not k[2]), reverse=True)[:12]
                top = f'{top} misses={miss}'
                pct = 100.0 * hit / max(1, tot)
                # warning, not info: this is opt-in instrumentation and the app's root
                # logger is above INFO under uvicorn, so info would go nowhere.
                logging.warning(
                    'decode shapes: %d decodes, %d distinct (B,T), %d (%.0f%%) hit a '
                    'captured graph; top(count,B,T)=%s', tot, len(keys), hit, pct, top)
        with torch.no_grad():
            if dev is not None:
                with dev.stream(compute_stream):
                    compute_stream.wait_stream(h2d_stream)
                    if cuda_graph:
                        logging.debug(f'{uuid_str}, Hit compute shape {shapes}')
                        recon = buckets[shapes](padded_token)
                    else:
                        recon = fn(padded_token)
                    logging.debug(f'{uuid_str}, done compute shape {shapes}')

                    ys = recon.cpu()
                compute_stream.synchronize()
            else:
                # no accelerator: plain eager decode, no streams to synchronize
                ys = fn(padded_token).cpu()
                logging.debug(f'{uuid_str}, done compute shape {shapes} (cpu)')
            if tracing.enabled:
                _trace_compute_stage(metas, t_compute, tracing.now_ns(), shapes, cuda_graph)
            _wait = _pt0 - getattr(padded_token, '_t_enq', _pt0)
            metrics.codec_batch(len(futures), int(shapes[0]) * int(shapes[1]), time.perf_counter() - _pt0, _wait)
            if CODEC_PROFILE:
                _codec_profile(len(futures), int(shapes[0]) * int(shapes[1]), time.perf_counter() - _pt0, _wait)
            for i, fut in enumerate(futures):
                out_len = padded_token_len[i] * 480
                ys_ = ys[i:i+1, :, :out_len]
                thread_safe_set_result(loop, fut, ys_)

def batch_thread_fn(loop):
    while True:
        uuid_str, batch = batch_queue.get()
        try:
            _batch_one(uuid_str, batch)
        except Exception as e:
            logging.exception(f'{uuid_str}, batch_thread_fn failed: {e}')
            thread_safe_set_exception(loop, [b[0] for b in batch], e)

def _batch_one(uuid_str, batch):
        logging.debug(f'{uuid_str}, enter batch_thread_fn')

        # ONE DECODE PER DISTINCT TOKEN LENGTH -- never pad a shorter item up to a longer
        # one. The NeuCodec decoder is non-causal (global attention over the window, conv
        # receptive field, ISTFT 'same' padding), so trailing pad tokens are right-context
        # the unpadded decode never had, and their influence reaches the samples we keep:
        # slicing off the padding's own output does not undo it. Measured on real LM
        # tokens (2026-09-22): a 180-token request batched with a 470-token one came back
        # at -1.3 dB SNR against decoding it alone -- the error louder than the speech,
        # and worst in the MIDDLE of the window, not at the seam. Padding to a CUDA-graph
        # bucket is the same bug with a bigger pad (4.7 dB SNR at bucket 500).
        # Two items of the SAME length are bit-identical batched or not (-90 dB, max|d|
        # 0.000), which is why grouping is the fix rather than a mitigation.
        # Cost: a batch of mixed lengths becomes several GPU calls. Correctness first --
        # this is the difference between "faster" and "faster at producing wrong audio".
        by_len = group_by_length(batch)

        for n, group in by_len.items():
            futures, tokens, metas = zip(*[(g[0], g[1], g[2]) for g in group])
            token_len = [len(t) for t in tokens]
            # every row is exactly n long, so this copies and never pads
            padded_token = make_pinned_batch(tokens, n)
            shapes = padded_token.shape
            logging.debug(f'{uuid_str}, batch shape {shapes} cpu ({len(by_len)} len-group(s))')

            if dev is not None:
                with dev.stream(h2d_stream):
                    padded_token_gpu = padded_token.to(device, non_blocking=True)
            else:
                padded_token_gpu = padded_token
            if tracing.enabled:
                _trace_batch_stage(metas, tracing.now_ns(), len(group), shapes)
            padded_token_gpu._t_enq = time.perf_counter()     # queue wait (metrics.codec_batch)
            compute_queue.put((uuid_str, padded_token_gpu, token_len, futures, metas))

async def dynamic_batching():
    # Event-driven: block until a request arrives, then give the batch MICROSLEEP to fill. The old loop slept
    # MICROSLEEP and polled forever, waking the event loop ~10k times a second even when idle; with the LM in this
    # process (LM_BACKEND=native) every wake-up takes the GIL from the LM's scheduling thread.
    need_sleep = True
    while True:
        batch = []
        if need_sleep:
            batch.append(await dynamic_batch_queue.get())
            await asyncio.sleep(MICROSLEEP)
        need_sleep = True
        while len(batch) < MAX_BATCH_SIZE and not dynamic_batch_queue.empty():
            try:
                request = await asyncio.wait_for(dynamic_batch_queue.get(), timeout=1e-9)
                batch.append(request)
                if len(batch) >= MAX_BATCH_SIZE:
                    need_sleep = False
                    break
            except asyncio.TimeoutError:
                break
        if not len(batch):
            continue

        uuid_str = str(uuid.uuid4())
        logging.debug(f'{uuid_str}, dynamic batching size {len(batch)}')
        if tracing.enabled:
            # queued -> picked up by this collector: the wait that MICROSLEEP and a
            # busy event loop add before the request is even part of a batch.
            t_batched = tracing.now_ns()
            for _, _, meta in batch:
                if meta is None:
                    continue
                tracing.record_span(
                    'codec.batch_wait', meta['t_enqueue'], t_batched, parent=meta['ctx'],
                    attrs={'batch.size': len(batch)},
                )
                meta['t_batched'] = t_batched
        try:
            batch_queue.put((uuid_str, batch))
        except Exception as e:
            # this task is the only feeder for the decode threads -- if it dies the whole
            # service stops decoding with no error surfaced anywhere. Never let it exit.
            logging.exception(f'{uuid_str}, dynamic_batching failed to enqueue: {e}')
            for fut, _, _ in batch:
                if not fut.done():
                    fut.set_exception(e)

def vc_compute_thread_fn(loop):
    while True:
        uuid_str, ys, futures, metas = vc_compute_queue.get()
        logging.debug(f'{uuid_str}, enter vc_compute_thread_fn, batch size {len(ys)}')
        t_compute = tracing.now_ns()
        try:
            tokens = batch_encode(ys)
            if tracing.enabled:
                t_done = tracing.now_ns()
                for meta in metas:
                    if meta is None:
                        continue
                    tracing.record_span(
                        'codec.encode_wait', meta['t_enqueue'], t_compute, parent=meta['ctx'],
                    )
                    tracing.record_span(
                        'codec.encode_gpu', t_compute, t_done, parent=meta['ctx'],
                        attrs={'batch.size': len(ys), 'codec.device': device},
                    )
            for i, fut in enumerate(futures):
                thread_safe_set_result(loop, fut, tokens[i])
        except Exception as e:
            logging.exception(f'{uuid_str}, vc_compute_thread_fn failed: {e}')
            thread_safe_set_exception(loop, futures, e)

def vc_batch_thread_fn(loop):
    while True:
        uuid_str, batch = vc_batch_queue.get()
        logging.debug(f'{uuid_str}, enter vc_batch_thread_fn, batch size {len(batch)}')
        try:
            futures, ys, metas = zip(*[(b[0], b[1], b[2]) for b in batch])
            vc_compute_queue.put((uuid_str, list(ys), futures, metas))
        except Exception as e:
            logging.exception(f'{uuid_str}, vc_batch_thread_fn failed: {e}')
            thread_safe_set_exception(loop, [b[0] for b in batch], e)

async def vc_dynamic_batching():
    # Event-driven: block until a request arrives, then give the batch MICROSLEEP to fill. The old loop slept
    # MICROSLEEP and polled forever, waking the event loop ~10k times a second even when idle; with the LM in this
    # process (LM_BACKEND=native) every wake-up takes the GIL from the LM's scheduling thread.
    need_sleep = True
    while True:
        batch = []
        if need_sleep:
            batch.append(await vc_dynamic_batch_queue.get())
            await asyncio.sleep(MICROSLEEP)
        need_sleep = True
        while len(batch) < MAX_BATCH_SIZE and not vc_dynamic_batch_queue.empty():
            try:
                request = await asyncio.wait_for(vc_dynamic_batch_queue.get(), timeout=1e-9)
                batch.append(request)
                if len(batch) >= MAX_BATCH_SIZE:
                    need_sleep = False
                    break
            except asyncio.TimeoutError:
                break
        if not len(batch):
            continue

        uuid_str = str(uuid.uuid4())
        logging.debug(f'{uuid_str}, vc dynamic batching size {len(batch)}')
        try:
            vc_batch_queue.put((uuid_str, batch))
        except Exception as e:
            logging.exception(f'{uuid_str}, vc_dynamic_batching failed to enqueue: {e}')
            for fut, _, _ in batch:
                if not fut.done():
                    fut.set_exception(e)

async def await_batched(future, what):
    """Wait on a batched worker future, bounded by BATCH_TIMEOUT.

    An unbounded wait means one wedged worker thread silently hangs every request
    that follows it -- the service looks alive and answers nothing.
    """
    if not BATCH_TIMEOUT:
        return await future
    try:
        return await asyncio.wait_for(future, timeout=BATCH_TIMEOUT)
    except asyncio.TimeoutError:
        logging.error(f'{what} timed out after {BATCH_TIMEOUT}s -- worker may be wedged')
        raise HTTPException(
            status_code=503,
            detail=f'{what} timed out after {BATCH_TIMEOUT}s',
        )

_codec_session = None


async def remote_codec(op: str, payload: bytes, dtype) -> np.ndarray:
    """A front end's codec call (CODEC_URL): POST raw little-endian bytes to the core's /internal/<op>."""
    global _codec_session
    if _codec_session is None or _codec_session.closed:
        _codec_session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                               timeout=aiohttp.ClientTimeout(total=BATCH_TIMEOUT or 300))
    async with _codec_session.post(f'{CODEC_URL}/internal/{op}', data=payload) as r:
        if r.status != 200:
            raise RuntimeError(f'codec core /internal/{op}: HTTP {r.status}: {(await r.text())[:200]}')
        return np.frombuffer(await r.read(), dtype=dtype).copy()


async def encode_audio(y):
    if CODEC_URL:
        return (await remote_codec('encode', np.asarray(y, dtype=np.float32).tobytes(), np.int32)).tolist()
    with tracing.span(
        'codec.encode',
        attrs={'codec.samples': len(y), 'codec.dynamic_batching': DYNAMIC_BATCHING},
    ) as sp:
        if DYNAMIC_BATCHING:
            future = asyncio.Future()
            await vc_dynamic_batch_queue.put((future, y, tracing.stage_meta(sp)))
            tokens = await await_batched(future, 'encode_audio')
        else:
            tokens = batch_encode([y])
            tokens = tokens[0]
        tracing.set_attributes(sp, {'codec.tokens': len(tokens)})
    return tokens

async def decode_speech_token(speech_token, parent=None):
    """`parent` pins the span to the request that asked for the decode.

    Needed because this is awaited from the streaming generator, which Starlette
    iterates in its own task -- and because everything downstream of the queue runs
    in the batching threads, where the ambient context is meaningless.
    """
    if isinstance(speech_token, str):
        d = list(map(int, re.findall(r's_(\d+)', speech_token)))
    else:       # the codes themselves (the stitcher has them; no "<|s_N|>" string round trip)
        d = list(speech_token)
    if not d:
        logging.warning(f'decode_speech_token received empty tokens from: {str(speech_token)[:100]}')
        return (sr, np.array([], dtype=np.float64))
    if CODEC_URL:
        return (sr, await remote_codec('decode', np.asarray(d, dtype=np.int32).tobytes(), np.float32))
    with tracing.span(
        'codec.decode', parent=parent,
        attrs={'codec.tokens': len(d), 'codec.dynamic_batching': DYNAMIC_BATCHING},
    ) as sp:
        if DYNAMIC_BATCHING:
            future = asyncio.Future()
            await dynamic_batch_queue.put((future, d, tracing.stage_meta(sp)))
            y_gen = await await_batched(future, 'decode_speech_token')
        else:
            audio_codes = torch.tensor(d)[None, None]
            y_gen = codec.decode_code(audio_codes.to(device))

        return (sr, y_gen[0, 0].cpu().numpy())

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

async def stream_speech(
    prompt,
    model,
    max_tokens,
    temperature,
    repetition_penalty,
    playback_speed,
    playback_overlap_speed,
    response_format,
    stream,
    request,
    stream_format="audio",
    stream_normalize=STREAM_NORMALIZE,
    stream_normalize_carry=STREAM_NORMALIZE_CARRY,
    speaking_rate=DEFAULT_SPEAKING_RATE,
    interleave=None,
    extra_headers=None,
):
    """`interleave` is the request's RequestInterleave (app/interleave.py) or None: when
    set, the prompt already carries the previous turns and the LM reader commits this
    turn's tokens to the store once generation finishes cleanly. `extra_headers` are
    added to every response shape (the X-Interleave-* headers)."""
    headers = {
        'accept': 'application/json',
        'Content-Type': 'application/json',
    }
    if TTS_API_KEY:
        headers['Authorization'] = f'Bearer {TTS_API_KEY}'

    json_data = {
        'model': model,
        'prompt': prompt,
        'max_tokens': max_tokens,
        'temperature': temperature,
        'repetition_penalty': repetition_penalty,
        'stream': True,
    }

    # `tts.stream` covers the whole response, which outlives this function: the
    # generator below is iterated by Starlette after we return, so the span is started
    # by hand here and ended in with_producer_cleanup(). Its context is the explicit
    # parent for everything that runs off this task (the LM producer, each decode).
    traced = tracing.enabled
    stream_span = tracing.start_span('tts.stream', attrs={
        'tts.model': model,
        'tts.max_tokens': max_tokens,
        'tts.temperature': temperature,
        'tts.prompt_chars': len(prompt),
        'tts.playback_speed': playback_speed,
        'tts.playback_overlap_speed': playback_overlap_speed,
        'tts.response_format': response_format,
        'tts.stream': stream,
        'tts.stream_format': stream_format,
        'tts.stream_normalize': stream_normalize,
        'tts.speaking_rate': speaking_rate,
        'tts.crossfade': STREAM_CROSSFADE,
        'tts.interleave_id': interleave.key if interleave is not None else '',
        'tts.interleave_turns': len(interleave.turns) if interleave is not None else 0,
        'tts.interleave_tokens': interleave.tokens if interleave is not None else 0,
    })
    stream_ctx = tracing.context_with(stream_span)
    t_stream_start = time.perf_counter() if traced else 0.0
    # Aggregates, attached to `tts.stream` when the response finishes. Aggregated
    # rather than spanned because a request streams thousands of LM tokens: a span
    # each would bury the trace (and cost more than the decode it measures).
    stats = {
        'tts.lm_wait_s': 0.0,       # time the stitcher sat blocked on the LM queue
        'tts.decode_wait_s': 0.0,   # time it sat blocked on codec decodes
        'tts.decodes': 0,
        'tts.chunks': 0,
        'tts.audio_bytes': 0,       # decoded (pre speaking-rate stretch) bytes
        'tts.ttfb_s': None,
    }

    def counted(b):
        """Count an emitted chunk (and the first one's latency)."""
        if traced:
            stats['tts.chunks'] += 1
            stats['tts.audio_bytes'] += len(b)
            if stats['tts.ttfb_s'] is None:
                stats['tts.ttfb_s'] = time.perf_counter() - t_stream_start
        return b

    async def decode_counted(speech_token, parent=None):
        """decode_speech_token + the aggregate "waiting for the codec" bookkeeping.

        The wait covers queueing, batching and the GPU alike -- `codec.batch_wait` /
        `codec.gpu_decode` inside the decode's own span say which of those it was.
        """
        t0 = time.perf_counter() if traced else 0.0
        out = await decode_speech_token(speech_token, parent=parent or stream_ctx)
        if traced:
            stats['tts.decode_wait_s'] += time.perf_counter() - t0
            stats['tts.decodes'] += 1
        return out

    queue = asyncio.Queue()

    async def generate_audio_stream():
        # The consumer blocks on `queue` until it sees a terminator, so EVERY exit path
        # of this producer must leave one behind -- including cancellation and unexpected
        # exceptions. A missing terminator strands the consumer forever, which under load
        # silently accumulates dead tasks until the event loop stops serving requests.
        #
        # `lm.generate` is the whole "waiting on vLLM" story from the producer's side:
        # lm.connect (POST -> response headers) + lm.first_token (headers -> first
        # speech token, i.e. prefill) + the tail of the token stream. Started by hand
        # rather than with a `with` so a cancelled producer -- the normal outcome of a
        # client disconnect -- is an event, not an ERROR span.
        lm_span = tracing.start_span('lm.generate', parent=stream_ctx, attrs={
            'lm.url': TTS_API if LM_BACKEND == 'http' else f'{LM_BACKEND}:{LM_MODEL}',
            'lm.model': model,
            'lm.max_tokens': max_tokens,
            'lm.temperature': temperature,
            'lm.repetition_penalty': repetition_penalty,
            'lm.prompt_chars': len(prompt),
            'lm.dummy_tokens': bool(DUMMY_TOKENS_FILE),
        })
        lm_ctx = tracing.context_with(lm_span)
        n_deltas = 0
        # Interleaved generation: everything the LM emits, saved as the next turn once
        # the stream ended cleanly. A `length` finish means max_tokens cut the speech
        # short -- the text says one thing and the tokens stop halfway, and a misaligned
        # pair is worse history than none.
        lm_text = []
        lm_done = False
        finish_reason = None
        # `request.is_disconnected()` performs a real ASGI receive on every call, and
        # aiohttp yields two lines per SSE event (the data line and the blank one), so
        # polling it per line meant ~2 receives per speech token -- pure overhead on the
        # GIL-bound loop, and one instrumented span each when tracing is on. Poll on a
        # time budget instead; the consumer closing the stream still cancels this task
        # immediately (with_producer_cleanup), so this only bounds how long a vanished
        # client can keep the LM generating.
        next_disconnect_check = 0.0

        async def client_gone():
            nonlocal next_disconnect_check
            now = time.monotonic()
            if now < next_disconnect_check:
                return False
            next_disconnect_check = now + DISCONNECT_POLL_S
            return await request.is_disconnected()

        try:
            # DUMMY_TOKENS mode: replay canned speech tokens (simulating the vLLM SSE
            # stream) instead of calling the LM. One token per event, DUMMY_REPEAT times.
            if DUMMY_TOKENS_FILE:
                toks = re.findall(r"<\|s_\d+\|>", DUMMY_TOKENS)
                for _ in range(max(1, DUMMY_REPEAT)):
                    for t in toks:
                        if await client_gone():
                            break
                        await queue.put({'result': t})
                        n_deltas += 1
                        if DUMMY_TOKEN_DELAY > 0:
                            await asyncio.sleep(DUMMY_TOKEN_DELAY)
                return

            # Interleave: with history in the prompt the LM can decide the utterance is
            # already over and emit end-of-speech after a handful of tokens (see FALLBACK_*
            # in app/interleave.py). Hold the first tokens back -- at most 1 s of speech,
            # about what the first decode window needs anyway, so the wait it can add is a
            # few milliseconds at 530 LM tok/s -- and if the LM stops before that many have
            # arrived, regenerate this chunk from the plain prompt: exactly what a request
            # without an interleave_id would have produced. Nothing has reached the stitcher
            # at that point, so the switch is invisible to the client.
            hold_tokens = (
                interleave.fallback_hold_tokens()
                if (INTERLEAVE_FALLBACK and interleave is not None) else 0
            )
            attempt_prompt = prompt
            fallback_used = False
            t_headers = None

            async def take(text):
                # One LM text delta, from either backend: count it, keep it for the
                # interleave store, and hand it to the stitcher -- or hold it back until
                # the fallback check below has seen enough speech tokens.
                nonlocal n_deltas, held, held_tokens, released
                if not n_deltas:
                    # prefill: what the request actually waited for
                    tracing.record_span('lm.first_token', t_headers, tracing.now_ns(),
                                        parent=lm_ctx)
                n_deltas += 1
                if interleave is not None:
                    lm_text.append(text)
                if released:
                    await queue.put({'result': text})
                else:
                    held.append(text)
                    held_tokens += text.count('<|s_')
                    if held_tokens >= hold_tokens:
                        for h in held:
                            await queue.put({'result': h})
                        held = []
                        released = True

            while True:
                held = []                   # deltas withheld from the stitcher so far
                held_tokens = 0
                released = hold_tokens == 0
                lm_text = []
                lm_done = False
                finish_reason = None
                json_data['prompt'] = attempt_prompt
                t_post = tracing.now_ns()
                if LM_BACKEND in ('inprocess', 'native'):
                    # Same body, same deltas, no HTTP hop (app/lm_inprocess.py, app/lm_native/).
                    t_headers = t_post
                    async for text, fr in lm_local.stream(attempt_prompt, json_data):
                        if await client_gone():
                            tracing.add_event(lm_span, 'client_disconnected')
                            break
                        finish_reason = fr or finish_reason
                        if text:
                            await take(text)
                    else:
                        lm_done = True
                    if not released and lm_done and interleave is not None and not fallback_used:
                        logging.warning(
                            f'interleave {interleave.key}: LM stopped after {held_tokens} speech '
                            f'tokens (< {hold_tokens}) -- regenerating without history'
                        )
                        tracing.add_event(lm_span, 'interleave_fallback', {
                            'lm.tokens': held_tokens, 'lm.hold': hold_tokens,
                        })
                        tracing.set_attributes(stream_span, {'tts.interleave_fallback': True})
                        fallback_used = True
                        attempt_prompt = interleave.plain_prompt()
                        continue
                    for h in held:          # short but final: release what there is
                        await queue.put({'result': h})
                    break
                async with aiohttp.ClientSession() as session:
                    async with session.post(
                        TTS_API,
                        headers=headers,
                        json=json_data,
                    ) as resp:
                        t_headers = tracing.now_ns()
                        tracing.record_span(
                            'lm.connect', t_post, t_headers, parent=lm_ctx,
                            attrs={'http.response.status_code': resp.status},
                        )
                        tracing.set_attributes(lm_span, {'http.response.status_code': resp.status})
                        if resp.status != 200:
                            error_text = await resp.text()
                            logging.error(f"Backend error: {resp.status} - {error_text}")
                            queue.put_nowait({'error': f'backend returned {resp.status}: {error_text[:200]}'})
                            return

                        async for line in resp.content:
                            if await client_gone():
                                tracing.add_event(lm_span, 'client_disconnected')
                                break
                            if line.startswith(b"data: "):
                                data_str = line.decode("utf-8").strip()[6:]
                                if data_str == "[DONE]":
                                    lm_done = True
                                    break
                                try:
                                    data_json = json.loads(data_str)
                                    delta = data_json["choices"][0]
                                    finish_reason = delta.get("finish_reason") or finish_reason
                                    if "text" in delta:
                                        # a core (LM_BACKEND=native) adds the codes; vLLM does not
                                        await take(speech_tokens.delta(delta["text"], delta.get("speech_codes")))
                                except json.JSONDecodeError:
                                    continue

                if not released and lm_done and interleave is not None and not fallback_used:
                    logging.warning(
                        f'interleave {interleave.key}: LM stopped after {held_tokens} speech '
                        f'tokens (< {hold_tokens}) -- regenerating without history'
                    )
                    tracing.add_event(lm_span, 'interleave_fallback', {
                        'lm.tokens': held_tokens, 'lm.hold': hold_tokens,
                    })
                    tracing.set_attributes(stream_span, {'tts.interleave_fallback': True})
                    fallback_used = True
                    attempt_prompt = interleave.plain_prompt()
                    continue
                for h in held:              # short but final: release what there is
                    await queue.put({'result': h})
                break

        except asyncio.CancelledError:
            tracing.add_event(lm_span, 'cancelled')
            raise
        except Exception as e:
            logging.exception(f'generate_audio_stream failed: {e}')
            tracing.record_exception(lm_span, e)
            queue.put_nowait({'error': str(e)})
        finally:
            tracing.end_span(lm_span, attrs={
                'lm.deltas': n_deltas, 'lm.finish_reason': finish_reason or '',
            })
            if interleave is not None:
                if lm_done and finish_reason != 'length':
                    # Synchronous and *before* the terminator below: the stitcher cannot
                    # finish the response until it sees None, so by the time the client
                    # has chunk N, chunk N is in the store for chunk N+1 -- whichever
                    # worker that one lands on.
                    ids = [int(m) for m in TOKEN_RE.findall(''.join(lm_text))]
                    turns = interleave.commit(ids)
                    if turns is not None:
                        logging.info(
                            f'interleave {interleave.key}: +{len(ids)} tokens -> '
                            f'{len(turns)} turns / {total_tokens(turns)} tokens retained'
                        )
                else:
                    logging.info(
                        f'interleave {interleave.key}: turn not stored '
                        f'(lm_done={lm_done}, finish_reason={finish_reason})'
                    )
            # unbounded queue -> put_nowait cannot block or raise, and is safe to run
            # while the task is being cancelled. A duplicate terminator is harmless:
            # the consumer stops at the first one and drops the queue.
            queue.put_nowait(None)

    producer_task = asyncio.create_task(generate_audio_stream())

    samples_per_token = sr // codebook_size                  # 480 samples / speech token
    chunk_size = int(playback_speed * codebook_size)         # tokens finalized per step (hop)
    overlap = int(playback_overlap_speed * codebook_size)    # neighbour-context tokens / side
    overlap_chunk = int((overlap / codebook_size) * sr)      # (legacy path only)
    ctx = max(1, overlap)                                     # crossfade needs >=1 token of context

    # crossfade width in samples, bounded so the ramp fits inside the context and
    # leaves a non-empty chunk core.
    xf = int(sr * (CROSSFADE_MS / 1000.0))
    xf = max(2, min(xf, ctx * samples_per_token, (chunk_size * samples_per_token) // 2))
    half = xf // 2

    all_ids = []

    def cos_ramp(n):
        # raised-cosine 0->1: derivative 0 at both ends, and up + reversed(up) == 1
        # -> equal-gain crossfade with no slope kink at the ramp edges.
        return 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, n)))

    def snap_to_zero_crossing(y_, margin=256):
        """(legacy path) trim to the nearest zero crossing near the chunk end."""
        if len(y_) < margin * 2:
            return y_
        search_region = y_[-margin:]
        zero_crossings = np.where(np.diff(np.signbit(search_region)))[0]
        if len(zero_crossings) > 0:
            cut = len(y_) - margin + zero_crossings[-1]
            return y_[:cut]
        return y_

    async def next_output():
        # Block on the queue rather than spinning on get_nowait()/sleep(1e-9): the spin
        # burns a full core on the single-threaded event loop, and if the producer ever
        # dies without a terminator it spins forever and starves every other request.
        if not traced:
            return await queue.get()
        t0 = time.perf_counter()
        out = await queue.get()
        # The vLLM wait from the consumer's side: how long the stitcher had nothing to
        # decode. Big here => the LM is what the request is waiting on, not the codec.
        stats['tts.lm_wait_s'] += time.perf_counter() - t0
        return out

    async def audio_stream_crossfade():
        """Streaming decode with context-primed windows + a raised-cosine crossfade
        at every chunk boundary.

        The NeuCodec decoder is non-causal (bidirectional attention over the window,
        conv receptive field, ISTFT 'same' padding), so a token decoded at the cold
        edge of an isolated chunk differs from the same token decoded with real
        neighbours -> splicing two chunks produces a click. Here each chunk is
        decoded with `ctx` tokens of real neighbour context on both sides (whose
        audio only warms the codec edges and is discarded), and adjacent chunk
        waveforms are blended over `xf` samples so the join is continuous.
        """
        all_ids.clear()
        text_buf = ""
        prev_xf = None        # samples held back straddling the last emitted boundary
        seg_start = 0                    # token index where the next window begins
        seg_len = chunk_size             # current window length; grows geometrically
        max_seg_tokens = max(chunk_size, int(STREAM_MAX_CHUNK_S * codebook_size))
        count = 0
        # running loudness state (STREAM_NORMALIZE): cumulative sum-of-squares / count of
        # active samples across the utterance so far, the running raw peak, and the
        # currently applied gain.
        norm_sq = 0.0
        norm_n = 0
        norm_peak = 0.0
        norm_gain_db = None
        # Seed from the rest of this reply (STREAM_NORMALIZE_CARRY). Each LiveKit chunk
        # is its own request, so without this every chunk re-estimates its gain from its
        # own first second and they land at different levels -- measured: 43% of replies
        # carried a >3 dB step between chunks. With it, every chunk of one reply is
        # normalized against the same accumulated statistic, and the estimate is drawn
        # from whole previous chunks rather than one biased opening.
        if stream_normalize and stream_normalize_carry and interleave is not None:
            norm_sq, norm_n, norm_peak = interleave.loudness()
            if norm_n:
                logging.debug(
                    f'interleave {interleave.key}: seeded loudness from '
                    f'{norm_n / sr:.1f}s of prior audio'
                )
        # Freeze the gain once this much voiced audio has been seen: a causal AGC that
        # keeps adapting produces audible mid-utterance gain drift ("damping"); a single
        # per-utterance trim from the first second is within ~1 dB of the full-utterance
        # estimate and moves nothing afterwards. Later peaks are absorbed by the limiter.
        norm_lock_n = int(NORM_LOCK_S * sr)
        # This turn's own loudness, kept apart from the seeded estimate above.
        own_sq, own_n, own_peak = 0.0, 0, 0.0
        # Peaky voices (crest factor ~19 dB, raw peaks already near full scale) hard-clip
        # audibly when RMS-boosted. Cap the boost so gained peaks stay <= LIMITER_DRIVE,
        # and round whatever still exceeds the knee with a tanh soft clip instead of the
        # flat-top hard clip (which crackles).
        LIMITER_KNEE = 0.85
        LIMITER_DRIVE = 1.4

        def normalize_chunk(y):
            nonlocal norm_sq, norm_n, norm_peak, norm_gain_db, own_sq, own_n, own_peak
            active = y[np.abs(y) > 10 ** (-50 / 20)]        # gate out silence (< -50 dBFS)
            # `own_*` measures THIS turn and never stops, so what gets handed to the next
            # chunk is the whole turn's level rather than whatever had been emitted by the
            # time the gain locked -- the locked prefix is the loud opening, which is the
            # bias this whole mechanism exists to remove. The estimate accumulators keep
            # the seed mixed in; the measurement must not, or summing the history would
            # count every earlier chunk again.
            if len(active):
                own_sq += float(np.sum(active.astype(np.float64) ** 2))
                own_n += len(active)
                own_peak = max(own_peak, float(np.abs(y).max()))
            locked = norm_gain_db is not None and norm_n >= norm_lock_n
            if not locked:
                if len(active):
                    norm_sq += float(np.sum(active.astype(np.float64) ** 2))
                    norm_n += len(active)
                    norm_peak = max(norm_peak, float(np.abs(y).max()))
                if not norm_n:
                    return y
                est_db = 10 * np.log10(norm_sq / norm_n)    # == 20*log10(active RMS)
                want_db = float(np.clip(TARGET_RMS_DB - est_db, -MAX_GAIN_DB, MAX_GAIN_DB))
                if norm_peak > 0:
                    want_db = min(want_db, 20 * np.log10(LIMITER_DRIVE / norm_peak))
                if norm_gain_db is None:
                    norm_gain_db = want_db
                else:
                    norm_gain_db += float(np.clip(want_db - norm_gain_db, -GAIN_SLEW_DB, GAIN_SLEW_DB))
            y = y * (10 ** (norm_gain_db / 20))
            over = np.abs(y) > LIMITER_KNEE
            if np.any(over):
                y = np.where(
                    over,
                    np.sign(y) * (LIMITER_KNEE + (1.0 - LIMITER_KNEE)
                                  * np.tanh((np.abs(y) - LIMITER_KNEE) / (1.0 - LIMITER_KNEE))),
                    y,
                )
            return y

        def to_bytes(y):
            if stream_normalize:
                y = normalize_chunk(y)
            return (np.clip(y, -1.0, 1.0) * 32767).astype(np.int16).tobytes()

        # left/past context: free latency-wise (tokens already exist), decoded then
        # sliced off; right/future context stays small because it delays emission.
        past_ctx = max(ctx, int(STREAM_PAST_CONTEXT_S * codebook_size))

        async def emit_step(s, e, is_last):
            nonlocal prev_xf, count
            if is_last:
                e = len(all_ids)
            ds = max(0, s - past_ctx)
            de = len(all_ids) if is_last else min(len(all_ids), e + ctx)
            if CODEC_DECODE_BUCKETS:
                # Decode a bucket length: take more of the REAL past tokens on the left (never padding, see
                # _batch_one) so the decode lands on a prewarmed CUDA graph and merges with others of that length.
                # Only where the stream has the tokens; otherwise the exact length, as before.
                n_dec = de - ds
                up = next((x for x in CODEC_DECODE_BUCKETS if x >= n_dec), None)
                if up is not None and de - up >= 0:
                    ds = de - up
                else:
                    # not enough tokens on the left (a short utterance): the next bucket DOWN instead, giving up
                    # some past context but keeping at least half of it (and the crossfade context)
                    need = de - s + min(s, max(ctx, past_ctx // 2))
                    down = next((x for x in reversed(CODEC_DECODE_BUCKETS) if need <= x <= n_dec), None)
                    if down is not None:
                        ds = de - down
            # one span per emitted chunk: the unit a client actually waits for, and the
            # parent of the decode so the batching stages hang off the right chunk.
            with tracing.span('tts.chunk', parent=stream_ctx, attrs={
                'chunk.index': stats['tts.chunks'],
                'chunk.tokens': e - s,
                'chunk.decode_tokens': de - ds,
                'chunk.is_last': is_last,
            }) as chunk_span:
                _, a = await decode_counted(
                    all_ids[ds:de],
                    parent=tracing.context_with(chunk_span),
                )
                if len(a) == 0:
                    return None
                off = ds * samples_per_token
                bk = s * samples_per_token        # boundary with the previous window
                be = e * samples_per_token        # boundary with the next window
                parts = []
                if s == 0:
                    emit_lo = 0
                else:
                    cx = a[bk - half - off: bk + half - off]
                    n = min(len(cx), len(prev_xf) if prev_xf is not None else 0)
                    if n > 0:
                        r = cos_ramp(n)
                        parts.append(prev_xf[:n] * (1.0 - r) + cx[:n] * r)
                    emit_lo = bk + half
                if is_last:
                    parts.append(a[emit_lo - off:])
                    prev_xf = None
                else:
                    parts.append(a[emit_lo - off: be - half - off])
                    prev_xf = a[be - half - off: be + half - off].copy()
                y = np.concatenate(parts) if len(parts) != 1 else parts[0]
                if len(y) == 0:
                    return None
                metrics.audio_seconds(len(y) / sr)
                if DEBUG_AUDIO:
                    sf.write(f'/app/app/{count}.wav', y, sr)
                    count += 1
                b = to_bytes(y)
                tracing.set_attributes(chunk_span, {
                    'chunk.samples': len(y),
                    'chunk.audio_bytes': len(b),
                })
                return b

        while True:
            output = await next_output()
            if output is None:
                break
            if "error" in output:
                raise HTTPException(status_code=400, detail=output["error"])
            codes = getattr(output["result"], 'codes', None)
            if codes is not None:
                # the native engine (or a core serving it) sent the codes with the text: no regex
                all_ids.extend(codes)
            else:
                text_buf += output["result"]
                last = 0
                for m in TOKEN_RE.finditer(text_buf):
                    all_ids.append(int(m.group(1)))
                    last = m.end()
                text_buf = text_buf[last:]
            # emit every window that now has its full right-hand context available.
            # Windows grow geometrically (STREAM_CHUNK_GROWTH, capped at
            # STREAM_MAX_CHUNK_S): the first stays at chunk_size for TTFB, later ones
            # decode near-one-shot, shrinking the non-causal decoder's window tilt.
            while seg_start + seg_len + ctx <= len(all_ids):
                b = await emit_step(seg_start, seg_start + seg_len, is_last=False)
                if b:
                    yield counted(b)
                    await asyncio.sleep(0)
                seg_start += seg_len
                seg_len = min(int(seg_len * max(1.0, STREAM_CHUNK_GROWTH)), max_seg_tokens)

        # flush the tail: one final decode covering all remaining tokens
        if seg_start < len(all_ids):
            b = await emit_step(seg_start, len(all_ids), is_last=True)
            if b:
                yield counted(b)
                await asyncio.sleep(0)
        elif prev_xf is not None and len(prev_xf):
            yield counted(to_bytes(prev_xf))
            await asyncio.sleep(0)

        # What this turn actually sounded like, for the next chunk of the same reply.
        # It has to happen here and not at commit time: the tokens are committed when
        # the LM finishes, which is before most of the audio exists. `update_loudness`
        # is a no-op when the turn has already aged out of the history.
        if stream_normalize and stream_normalize_carry and interleave is not None and own_n:
            interleave.update_loudness(own_sq, own_n, own_peak)

    async def audio_stream_legacy():
        buffer = []
        to_yield = 0
        count = 0
        leftover = np.array([], dtype=np.float64)

        while True:
            output = await next_output()

            if output is None:
                break

            if "error" in output:
                raise HTTPException(status_code=400, detail=output["error"])

            output = output["result"]

            buffer.append(output)

            if len(buffer) % chunk_size == 0:
                _, y = await decode_counted("".join(buffer))
                if len(y) == 0:
                    continue
                y_ = y[to_yield : -overlap_chunk]
                y_ = np.clip(y_, -1.0, 1.0)
                y_ = np.concatenate([leftover, y_]) if len(leftover) else y_
                trimmed = snap_to_zero_crossing(y_)
                leftover = y_[len(trimmed):]

                if DEBUG_AUDIO:
                    sf.write(f'/app/app/{count}.wav', trimmed, sr)

                yield counted((trimmed * 32767).astype(np.int16).tobytes())
                await asyncio.sleep(0)

                if to_yield == 0:
                    to_yield = len(y) - to_yield - overlap_chunk

                buffer = buffer[-chunk_size:]
                count += 1

        if len(buffer):
            _, y = await decode_counted("".join(buffer))
            if len(y) == 0 and len(leftover):
                yield counted((leftover * 32767).astype(np.int16).tobytes())
                await asyncio.sleep(0)
                return
            elif len(y) == 0:
                return
            y_ = y[to_yield :]
            y_ = np.clip(y_, -1.0, 1.0)
            y_ = np.concatenate([leftover, y_]) if len(leftover) else y_

            if DEBUG_AUDIO:
                sf.write(f'/app/app/{count}.wav', y_, sr)

            yield counted((y_ * 32767).astype(np.int16).tobytes())
            await asyncio.sleep(0)
        elif len(leftover):
            yield counted((leftover * 32767).astype(np.int16).tobytes())
            await asyncio.sleep(0)

    def with_producer_cleanup(gen):
        """Cancel the LM-reader task whenever the consumer stops.

        On client disconnect the response generator is closed but the producer task
        keeps running; under sustained load those orphans pile up and hold aiohttp
        sessions/sockets open until the app stops responding.
        """
        async def _wrapped():
            try:
                async for chunk in gen:
                    yield chunk
            except Exception as e:
                tracing.record_exception(stream_span, e)
                raise
            finally:
                if not producer_task.done():
                    producer_task.cancel()
                # the only place that runs for every exit path of the response,
                # streaming or not -- so it is where `tts.stream` ends.
                tracing.end_span(stream_span, attrs=stats)
        return _wrapped()

    stitched = audio_stream_crossfade() if STREAM_CROSSFADE else audio_stream_legacy()
    if abs(speaking_rate - 1.0) > 1e-6:
        # speaking rate = pitch-preserving WSOLA on the stitched PCM (app/timestretch.py).
        # Sits after crossfade + loudness normalization and before the format/transport
        # layers, so every response mode (pcm/wav, raw/SSE, buffered) gets it and the
        # token/decode pipeline is untouched. Stateful across chunks, ~55 ms lookahead.
        stitched = time_stretch_pcm16(stitched, speaking_rate, sr)
    if FADE_IN_MS > 0:
        # Last stage before transport, so it shapes exactly the first samples a caller hears
        # whatever came before (crossfade, loudness gain, time stretch). See app/fade.py.
        stitched = fade_in_pcm16(stitched, int(round(FADE_IN_MS * sr / 1000)))
    func = with_producer_cleanup(stitched)
    return await audio_response(func, response_format, stream, stream_format, extra_headers)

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
                media_type="audio/L16; rate=24000; channels=1",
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
    # "tokens": no audio -- JSON with the LM's speech-token ids (app/speech_tokens.py)
    response_format: Literal["pcm", "wav", "tokens"] = "pcm"
    # response_format=tokens only: also return the exact prompt the LM saw (interleave history included)
    return_prompt: bool = False
    # "audio" = raw audio bytes (default, back-compat); "sse" = OpenAI-style
    # Server-Sent Events with base64 PCM deltas (required by livekit openai TTS plugin).
    stream_format: Literal["audio", "sse"] = "audio"
    temperature: float = DEFAULT_TEMPERATURE
    repetition_penalty: float = DEFAULT_REPETITION_PENALTY
    max_tokens: int = DEFAULT_MAX_TOKENS
    stream: bool = True
    playback_speed: float = DEFAULT_PLAYBACK_SPEED
    playback_overlap_speed: float = DEFAULT_PLAYBACK_OVERLAP_SPEED
    # per-request override of the STREAM_NORMALIZE env default (utterance loudness
    # normalization toward TARGET_RMS_DB in the crossfade stitcher).
    stream_normalize: bool = STREAM_NORMALIZE
    # Carry the loudness estimate across the chunks that share an `interleave_id`, so a
    # chunked reply keeps one level instead of re-estimating per chunk (env
    # STREAM_NORMALIZE_CARRY). No effect without an interleave_id.
    stream_normalize_carry: bool = STREAM_NORMALIZE_CARRY
    # speaking rate: 1.0 = as generated, 1.3 = 30% faster, 0.8 = slower; pitch preserved
    # (WSOLA time stretch on the decoded audio, app/timestretch.py). `speed` is accepted as
    # an alias so OpenAI-compatible clients (e.g. the livekit openai TTS plugin) work as is.
    speaking_rate: float = Field(
        DEFAULT_SPEAKING_RATE, ge=MIN_RATE, le=MAX_RATE,
        validation_alias=AliasChoices('speaking_rate', 'speed'),
    )
    # Interleaved generation (app/interleave.py): requests that share an interleave_id are
    # prompted with the previous turns' text + speech tokens, in the interleaved format the
    # LM was trained on, so a reply an agent chunks into several TTS calls (LiveKit sentence
    # chunks) keeps one continuous prosody instead of restarting cold at every chunk.
    # Aliases `request_id` / `context_id`; the `X-Interleave-Id` (or `X-Context-Id`) request
    # header works too, for clients that cannot add body fields. Omit it for independent
    # utterances. Ignored when INTERLEAVE_STORE=off.
    interleave_id: Optional[str] = Field(
        None, max_length=256,
        validation_alias=AliasChoices('interleave_id', 'request_id', 'context_id'),
    )
    # How many previous turns of this id go into the prompt. The store retains
    # MAX_RETAIN_INTERLEAVE (default 5), so asking for more than that gets what is there;
    # 0 means "no turn limit" and leaves INTERLEAVE_MAX_S the only bound.
    max_retain_interleave: int = Field(MAX_RETAIN_INTERLEAVE, ge=0, le=64)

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
    """Liveness: 503 only when this process cannot serve again without a restart (the native LM engine died)."""
    if LM_BACKEND == 'native':
        eng = lm_native.engine_if_loaded()
        if eng is not None and not eng.alive:
            return JSONResponse({'status': 'lm engine dead'}, status_code=503)
    return {'status': 'ok'}


@app.get('/ready')
async def ready():
    """Readiness: 503 while draining (DRAIN_FLAG exists: a preStop hook or app/serve_fused.py creates it), so the
    Service stops sending new requests while the ones in flight finish."""
    if metrics.draining():
        return JSONResponse({'status': 'draining'}, status_code=503)
    if LM_BACKEND == 'native' and lm_native.engine_if_loaded() is None:
        return JSONResponse({'status': 'loading'}, status_code=503)
    return {'status': 'ready'}


_metrics_session = None


@app.get('/metrics')
async def prometheus_metrics():
    """Prometheus metrics (app/metrics.py). A fused front end (CODEC_URL) adds the core's, labelled component."""
    global _metrics_session
    own = metrics.render()
    if own is None:
        raise HTTPException(status_code=404, detail='prometheus_client is not installed')
    if not CODEC_URL:
        return Response(own, media_type='text/plain; version=0.0.4; charset=utf-8')
    core = b''
    try:
        if _metrics_session is None or _metrics_session.closed:
            _metrics_session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5))
        async with _metrics_session.get(f'{CODEC_URL}/metrics') as r:
            if r.status == 200:
                core = await r.read()
    except Exception as e:   # the front end's own metrics still go out
        logging.warning(f'core /metrics unavailable: {e}')
    body = metrics.merge({'frontend': own.decode(), **({'core': core.decode()} if core else {})})
    return Response(body, media_type='text/plain; version=0.0.4; charset=utf-8')


@app.get('/v1/audio/speaker')
async def speaker():
    return SPEAKERS

def interleave_context(key):
    """The texts of an interleave id's stored turns, oldest first: the call's language for
    the normalizer (llm_normalizer.number_language). Empty on any store error."""
    if not key or interleave_store is None:
        return ()
    try:
        return tuple(t.text for t in interleave_store.get(key))
    except Exception as e:
        logging.warning(f'interleave {key}: store read failed, normalizing without context: {e}')
        return ()


def load_interleave(key, voice, text, max_tokens, max_retain):
    """Read an interleave id's history and size it for this request (app/interleave.py).

    Returns (RequestInterleave, max_tokens): the turns that go into the prompt -- the
    trailing run in this voice, capped to `max_retain` turns and left-trimmed to
    INTERLEAVE_MAX_S and to the LM window -- and the request's max_tokens clamped so
    prompt + generation fit LM_MAX_MODEL_LEN. A store read failure degrades to no history
    rather than failing the request.
    """
    with tracing.span('tts.interleave', attrs={'interleave.id': key}) as sp:
        try:
            history = interleave_store.get(key)
        except Exception as e:
            logging.warning(f'interleave {key}: store read failed, generating cold: {e}')
            history = []
        turns, fitted = fit_interleave(
            select_voice(history, voice), text, max_tokens,
            LM_MAX_MODEL_LEN, INTERLEAVE_MAX_TOKENS, INTERLEAVE_MIN_GEN_TOKENS,
            max_retain, voice,
        )
        ctx = RequestInterleave(store=interleave_store, key=key, voice=voice, text=text,
                                turns=turns, max_retain=max_retain)
        logging.info(
            f'interleave {key}: {len(turns)}/{len(history)} turns, {ctx.tokens} speech '
            f'tokens in prompt'
            + (f', max_tokens {max_tokens} -> {fitted}' if fitted != max_tokens else '')
        )
        tracing.set_attributes(sp, {
            'interleave.history_turns': len(history),
            'interleave.turns': len(turns),
            'interleave.tokens': ctx.tokens,
            'interleave.max_retain': max_retain,
            'interleave.max_tokens': fitted,
        })
        return ctx, fitted


def prompt_for_log(prompt):
    """Collapse speech-token runs so an interleaved prompt (thousands of tokens) logs as
    one line."""
    return re.sub(
        r'(?:<\|s_\d+\|>)+',
        lambda m: f'<{m.group(0).count("<|s_")} speech tokens>',
        prompt,
    )


@app.get('/v1/audio/interleave/{interleave_id}')
async def get_interleave(interleave_id: str):
    """Inspect an interleave id: the retained turns (text + token counts, not the tokens)."""
    if interleave_store is None:
        raise HTTPException(status_code=400, detail='interleaved generation is disabled (INTERLEAVE_STORE=off)')
    turns = interleave_store.get(interleave_id)
    return {
        'interleave_id': interleave_id,
        'turns': [
            {'voice': t.voice, 'text': t.text, 'tokens': len(t.tokens), 'ts': t.ts}
            for t in turns
        ],
        'tokens': total_tokens(turns),
        'max_retain': MAX_RETAIN_INTERLEAVE,
        'max_tokens': INTERLEAVE_MAX_TOKENS,
        'ttl_s': INTERLEAVE_TTL_S,
    }


@app.delete('/v1/audio/interleave/{interleave_id}')
async def delete_interleave(interleave_id: str):
    """Forget an interleave id (e.g. when the agent session ends); the next request on it
    starts cold. Idle ids expire by themselves after INTERLEAVE_TTL_S."""
    if interleave_store is None:
        raise HTTPException(status_code=400, detail='interleaved generation is disabled (INTERLEAVE_STORE=off)')
    return {'interleave_id': interleave_id, 'deleted': interleave_store.delete(interleave_id)}


async def speech_tokens_response(data, prompt, max_tokens, interleave, normalized):
    """response_format=tokens: the same prompt and sampling as an audio request, the LM's speech tokens back as
    JSON, no codec. A clean finish (not `length`) is committed to the interleave store like an audio turn, so the
    next chunk of the reply keeps its context."""
    body = {'model': data.model, 'prompt': prompt, 'max_tokens': max_tokens,
            'temperature': data.temperature, 'repetition_penalty': data.repetition_penalty}
    if DUMMY_TOKENS_FILE:
        completion, finish = DUMMY_TOKENS, 'stop'
    elif LM_BACKEND in ('inprocess', 'native'):
        completion, finish = await speech_tokens.collect(lm_local.stream(prompt, {**body, 'stream': True}))
    else:
        headers = {'accept': 'application/json', 'Content-Type': 'application/json'}
        if TTS_API_KEY:
            headers['Authorization'] = f'Bearer {TTS_API_KEY}'
        try:
            async with aiohttp.ClientSession() as session:
                completion, finish = await speech_tokens.collect(
                    speech_tokens.http_deltas(session.post, TTS_API, headers, body))
        except RuntimeError as e:
            raise HTTPException(status_code=502, detail=str(e))
    ileave = None
    if interleave is not None:
        ids = speech_tokens.parse_ids(completion)
        stored = interleave.commit(ids) if finish != 'length' else None
        ileave = {'id': interleave.key, 'history_turns': len(interleave.turns),
                  'stored': stored is not None}
    return JSONResponse(
        speech_tokens.response_body(model=data.model, voice=data.voice, text_in=data.input, normalized=normalized,
                                    completion=completion, finish_reason=finish,
                                    prompt=prompt if data.return_prompt else None, interleave=ileave),
        headers=interleave.headers() if interleave is not None else None)


@app.post('/v1/audio/speech')
async def tts_stream(data: TTSRequest, request: Request = None):
    speaker = data.voice
    max_tokens = data.max_tokens
    interleave = None
    # body field first; the header is for clients that cannot add body fields
    interleave_key = data.interleave_id or (
        request.headers.get('x-interleave-id') or request.headers.get('x-context-id')
        if request is not None else None
    )

    if DUMMY_TOKENS_FILE:
        # tokens are replayed from DUMMY_TOKENS_FILE; the prompt is unused.
        prompt = ''
    else:
        context = interleave_context(interleave_key) if data.mode == NormalizerMode.llm else ()
        s = await normalize_request_text(data, fallback_to_rule=True, context=context)
        logging.info(f'normalized: {s}')
        if not re.search(r'\w', s):
            # Nothing left to say, e.g. a chunk that was only an agent's tool call: sanitizing
            # leaves "" and _post_normalize a ".". Given that, the LM makes up a phrase of its
            # own ("See ya!", "Did we get that right?": 3 of 12 takes, up to 4.7 s). An empty
            # response in the shape asked for; no LM call, nothing stored for interleave.
            if data.response_format == 'tokens':
                return JSONResponse(speech_tokens.response_body(
                    model=data.model, voice=speaker, text_in=data.input, normalized=s, completion='',
                    finish_reason=None, prompt='' if data.return_prompt else None))
            return await audio_response(_no_audio(), data.response_format, data.stream, data.stream_format)
        if interleave_key and interleave_store is not None:
            interleave, max_tokens = load_interleave(
                interleave_key, speaker, s, data.max_tokens, data.max_retain_interleave,
            )
        # with no history this is exactly the plain single-turn prompt
        prompt = build_prompt(interleave.turns if interleave is not None else [], speaker, s)
        logging.info(f'prompt: {prompt_for_log(prompt)}')

    if data.response_format == 'tokens':
        return await speech_tokens_response(data, prompt, max_tokens, interleave,
                                            normalized=s if not DUMMY_TOKENS_FILE else data.input)

    return await stream_speech(
        prompt=prompt,
        model=data.model,
        max_tokens=max_tokens,
        temperature=data.temperature,
        repetition_penalty=data.repetition_penalty,
        playback_speed=data.playback_speed,
        playback_overlap_speed=data.playback_overlap_speed,
        response_format=data.response_format,
        stream=data.stream,
        request=request,
        stream_format=data.stream_format,
        stream_normalize=data.stream_normalize,
        stream_normalize_carry=data.stream_normalize_carry,
        speaking_rate=data.speaking_rate,
        interleave=interleave,
        extra_headers=interleave.headers() if interleave is not None else None,
    )

def batch_encode(ys):
    if tiny_encoder is not None:
        # one clip per call: nothing is padded, so a clip's codes do not depend on what it was batched with
        return [tiny_encoder.encode_code(y).cpu() for y in ys]
    with torch.no_grad():
        ys_pt = [codec._prepare_audio(torch.tensor(ys[i])[None, None])[0, 0] for i in range(len(ys))]
        features = codec.feature_extractor(ys_pt, sampling_rate=16_000, return_tensors="pt")
        semantic_features = features.input_features.to('cuda')
        padded = pad_sequence(ys_pt, batch_first=True)[:,None]
        acoustic_emb = codec.CodecEnc(padded.to('cuda'))
        acoustic_emb = acoustic_emb.transpose(1, 2)
        semantic_output = (
            codec.semantic_model(semantic_features).hidden_states[16].transpose(1, 2)
        )
        semantic_encoded = codec.SemanticEncoder_module(semantic_output)
        if acoustic_emb.shape[-1] != semantic_encoded.shape[-1]:
            min_len = min(acoustic_emb.shape[-1], semantic_encoded.shape[-1])
            acoustic_emb = acoustic_emb[:, :, :min_len]
            semantic_encoded = semantic_encoded[:, :, :min_len]        
        concat_emb = torch.cat([semantic_encoded, acoustic_emb], dim=1)
        concat_emb = codec.fc_prior(concat_emb.transpose(1, 2)).transpose(1, 2)

        _, fsq_codes, _ = codec.generator(concat_emb, vq=True)
        lens = features.attention_mask.sum(dim=1)
        fsq_codes = fsq_codes.cpu()

        tokens = []
        for i in range(lens.shape[0]):
            tokens.append(fsq_codes[i, 0, :lens[i]])
        
        return tokens


@app.post('/v1/audio/vc')
async def vc_stream(
    reference_audio: bytes = File(..., description="Reference audio"),
    reference_text: str = Form(..., description="Reference text"),
    generate_text: str = Form(..., description="Text to generate"),
    model: str = Form(default=MODEL_NAME, description="Model name"),
    response_format: str = Form(default="pcm", description="Response format: pcm or wav"),
    temperature: float = Form(default=DEFAULT_TEMPERATURE, description="Temperature"),
    repetition_penalty: float = Form(default=DEFAULT_REPETITION_PENALTY, description="Repetition penalty"),
    max_tokens: int = Form(default=DEFAULT_MAX_TOKENS, description="Max tokens"),
    stream: bool = Form(default=True, description="Stream response"),
    playback_speed: float = Form(default=DEFAULT_PLAYBACK_SPEED, description="Playback speed"),
    playback_overlap_speed: float = Form(default=DEFAULT_PLAYBACK_OVERLAP_SPEED, description="Playback overlap speed"),
    speaking_rate: float = Form(default=DEFAULT_SPEAKING_RATE, ge=MIN_RATE, le=MAX_RATE,
                                description="Speaking rate (1.0 = as generated, 1.3 = faster), pitch preserved"),
    request: Request = None
):
    file_like = io.BytesIO(reference_audio)
    with tracing.span('vc.load_audio', attrs={'audio.bytes': len(reference_audio)}):
        y, _ = librosa.load(file_like, sr=16000)

    codes = await encode_audio(y)

    reference_text = sanitize_markdown(reference_text)
    generate_text = sanitize_markdown(generate_text)

    tokens = ''.join([f'<|s_{i}|>' for i in codes])
    prompt = f"<|im_start|>{reference_text}<|speech_start|>{tokens}<|im_end|><|im_start|>{generate_text}<|speech_start|>"
    logging.debug(f'prompt: {prompt}')

    return await stream_speech(
        prompt=prompt,
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        repetition_penalty=repetition_penalty,
        playback_speed=playback_speed,
        playback_overlap_speed=playback_overlap_speed,
        response_format=response_format,
        stream=stream,
        request=request,
        speaking_rate=speaking_rate,
    )

if LM_BACKEND == 'native':
    # The fused core's internal API (see CODEC_URL in app/env.py): what front-end workers call instead of a vLLM
    # server and a codec of their own. Bind the core to localhost; these routes are not for clients.

    @app.get('/v1/models')
    async def core_models():
        return {'object': 'list', 'data': [{'id': MODEL_NAME, 'object': 'model', 'owned_by': 'tts-api-native'}]}

    @app.post('/v1/completions')
    async def core_completions(request: Request):
        """vLLM's /v1/completions for one prompt, streaming or not, from the in-process engine. Each SSE chunk
        also carries `speech_codes` (the N of its <|s_N|> tokens), which tts-api uses instead of a regex."""
        body = await request.json()
        params = {'max_tokens': int(body.get('max_tokens') or 16),
                  'temperature': float(body.get('temperature', 1.0)),
                  'repetition_penalty': float(body.get('repetition_penalty', 1.0))}
        prompt, model = body['prompt'], body.get('model', MODEL_NAME)
        if not body.get('stream'):
            completion, finish = await speech_tokens.collect(lm_local.stream(prompt, params))
            return {'object': 'text_completion', 'model': model,
                    'choices': [{'index': 0, 'text': completion, 'finish_reason': finish}]}

        async def sse():
            gen = lm_local.stream(prompt, params)
            try:
                async for text, fr in gen:
                    yield 'data: ' + json.dumps({'object': 'text_completion', 'model': model, 'choices': [
                        {'index': 0, 'text': str(text), 'finish_reason': fr,
                         'speech_codes': getattr(text, 'codes', None)}]}) + '\n\n'
                yield 'data: [DONE]\n\n'
            finally:
                await gen.aclose()       # a front end that hung up: abort the sequence in the engine
        return StreamingResponse(sse(), media_type='text/event-stream')

    @app.post('/internal/decode')
    async def core_decode(request: Request):
        """int32 speech codes in, float32 PCM (24 kHz) out, through this process's batched codec."""
        codes = np.frombuffer(await request.body(), dtype=np.int32).tolist()
        _, y = await decode_speech_token(codes)
        return Response(np.asarray(y, dtype=np.float32).tobytes(), media_type='application/octet-stream')

    @app.post('/internal/encode')
    async def core_encode(request: Request):
        """float32 audio (16 kHz) in, int32 speech codes out (the VC reference clip)."""
        y = np.frombuffer(await request.body(), dtype=np.float32).copy()
        codes = await encode_audio(y)
        return Response(np.asarray([int(c) for c in codes], dtype=np.int32).tobytes(),
                        media_type='application/octet-stream')

if len(SENTRY_DSN):
    @app.get("/sentry-debug")
    async def trigger_error():
        division_by_zero = 1 / 0

app.state.background_dynamic_batching = asyncio.create_task(dynamic_batching())
app.state.background_vc_dynamic_batching = asyncio.create_task(vc_dynamic_batching())

if CODEC_MASKED_BATCH and CODEC_MASKED_PREWARM_T and device_type == "cuda" and codec is not None:
    _t = time.time()
    for _tp in range(CODEC_PAD_TO, CODEC_MASKED_PREWARM_T + 1, CODEC_PAD_TO):
        _b = 1
        while _b <= CODEC_MASKED_MAX_ROWS:
            _masked_graph(_b, _tp)
            _b *= 2
    logging.warning(f'prewarmed {len(masked_graphs)} masked codec CUDA graphs (up to {CODEC_MASKED_PREWARM_T} tokens'
                    f' x batch 1..{CODEC_MASKED_MAX_ROWS}) in {time.time() - _t:.1f} s')

loop = asyncio.get_running_loop()
t1 = threading.Thread(
    target=batch_thread_fn,
    args=(loop,),
    daemon=True
)
t1.start()
t2 = threading.Thread(
    target=compute_thread_fn,
    args=(loop,),
    daemon=True
)
t2.start()
t3 = threading.Thread(
    target=vc_batch_thread_fn,
    args=(loop,),
    daemon=True
)
t3.start()
t4 = threading.Thread(
    target=vc_compute_thread_fn,
    args=(loop,),
    daemon=True
)
t4.start()
app.state.batch_thread = t1
app.state.compute_thread = t2
app.state.vc_batch_thread = t3
app.state.vc_compute_thread = t4