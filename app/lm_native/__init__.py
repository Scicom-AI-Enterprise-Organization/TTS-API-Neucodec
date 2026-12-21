"""Native LM (LM_BACKEND=native): the TTS LM in this process on our own engine (torch + FlashInfer), no vLLM.

`stream()` has the contract of `app.lm_inprocess.stream()` (and so of the SSE path): it yields
(text_delta, finish_reason) with finish_reason None until the last item, so the producer in app/main.py and
everything after it (interleave hold-back, stitcher, loudness, fade-in) run unchanged. The codec and the LM share
one process and one GPU: no second server, no HTTP hop, one card.

Run it with ONE uvicorn worker: every worker would load its own engine.
"""
import asyncio
import logging
import os

from app.env import (LM_CUDA_GRAPH, LM_SWITCH_INTERVAL, LM_KV_GB, LM_MAX_MODEL_LEN, LM_MAX_NUM_SEQS, LM_MODEL, LM_PREFILL_BUDGET,
                     LM_REVISION)

_engine = None
_lock = None


def resolve(model: str, revision: str | None) -> str:
    if os.path.isdir(model):
        return model
    from huggingface_hub import snapshot_download
    return snapshot_download(model, revision=revision or None)


def engine_if_loaded():
    """The engine once loaded, else None (health and readiness checks; never loads it)."""
    return _engine


async def get_engine():
    """The engine, created once (at startup, see app.main). Loading runs off the event loop."""
    global _engine, _lock
    if _engine is not None:
        return _engine
    if _lock is None:
        _lock = asyncio.Lock()
    async with _lock:
        if _engine is None:
            def build():
                from transformers import AutoTokenizer
                from app.lm_native.engine import Engine
                path = resolve(LM_MODEL, LM_REVISION)
                tok = AutoTokenizer.from_pretrained(path)
                return Engine(path, tok, max_seqs=LM_MAX_NUM_SEQS or 128, kv_gb=LM_KV_GB,
                              max_model_len=LM_MAX_MODEL_LEN, prefill_budget=LM_PREFILL_BUDGET,
                              cuda_graph=LM_CUDA_GRAPH)
            logging.info(f'native LM: loading {LM_MODEL}@{LM_REVISION or "main"}')
            loop = asyncio.get_running_loop()
            _engine = await loop.run_in_executor(None, build)
            _engine.dispatch = loop.call_soon_threadsafe   # deliveries run on this (the app's only) event loop
            from app import metrics
            metrics.register_lm(lambda: _engine)
            if LM_SWITCH_INTERVAL > 0:
                import sys
                sys.setswitchinterval(LM_SWITCH_INTERVAL)
                logging.info(f'native LM: GIL switch interval {LM_SWITCH_INTERVAL * 1e3:.2f} ms')
    return _engine


def engine_or_none():
    return _engine


async def stream(prompt, body, engine=None):
    """Yield (text_delta, finish_reason) like the SSE path. Sampling = the body's temperature,
    repetition_penalty and max_tokens, as vLLM applied them. A consumer that stops early (client gone, task
    cancelled) aborts the request, so nothing keeps generating for nobody."""
    eng = engine or await get_engine()
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()
    ids = eng.tok(prompt).input_ids
    if eng.dispatch is not None:     # the engine calls sinks on this loop already (see Engine.dispatch)
        sink = lambda text, fr: q.put_nowait((text, fr))  # noqa: E731
    else:
        sink = lambda text, fr: loop.call_soon_threadsafe(q.put_nowait, (text, fr))  # noqa: E731
    seq = eng.submit(ids, body['max_tokens'], body['temperature'], body['repetition_penalty'], sink)
    finished = False
    try:
        while True:
            text, fr = await q.get()
            if fr and fr.startswith('error'):
                finished = True
                raise RuntimeError(f'native LM: {fr}')
            if text or fr:
                yield text, fr
            if fr:
                finished = True
                return
    finally:
        if not finished:
            eng.abort(seq)
