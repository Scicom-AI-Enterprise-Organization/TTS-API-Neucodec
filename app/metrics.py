"""Prometheus metrics, and the drain flag that /ready reports.

GET /metrics serves, in Prometheus text format:
  tts_requests_total{route,status}         requests answered, by route and HTTP status
  tts_requests_in_flight{route}            requests still being answered (streams included): watch it fall to 0
                                           during a drain
  tts_request_ttfb_seconds{route}          time to the first response byte (the first audio chunk when streaming)
  tts_request_duration_seconds{route}      time to the last byte
  tts_audio_seconds_total                  seconds of audio the streaming stitcher emitted
  tts_codec_batches_total, tts_codec_rows_total, tts_codec_tokens_total
  tts_codec_batch_seconds                  one codec batch on the GPU, readback included
  tts_codec_queue_wait_seconds             time a decode waited for the codec thread
  tts_lm_*                                 the native LM engine (LM_BACKEND=native): running / waiting sequences,
                                           free KV pages, steps, generated and prompt tokens, finished sequences
  tts_draining                             1 once this process is draining

Several uvicorn workers: set PROMETHEUS_MULTIPROC_DIR to an empty directory before starting them and every worker's
series are summed into each scrape (app/serve_fused.py does). Without it each worker answers for itself only.
The fused front ends (CODEC_URL set) append the core's /metrics to their own, so one scrape of the public port sees
the GPU side too; the core listens on localhost only.

No prometheus_client installed: every call here is a no-op and /metrics answers 404, so an image built without it
still serves.
"""
import os
import time

DRAIN_FLAG = os.environ.get('DRAIN_FLAG', '/dev/shm/tts-api-draining')

try:
    import prometheus_client as pc
    from prometheus_client import multiprocess
except ImportError:  # pragma: no cover
    pc = None

_MP = bool(os.environ.get('PROMETHEUS_MULTIPROC_DIR'))
_ROUTES = ('/v1/audio/speech', '/v1/audio/vc', '/v1/audio/normalize', '/v1/completions', '/internal/decode',
           '/internal/encode')

if pc is not None:
    _B_FAST = (.01, .025, .05, .075, .1, .15, .2, .3, .5, .75, 1, 1.5, 2, 3, 5, 10)
    _B_LONG = (.1, .25, .5, 1, 2, 3, 5, 7.5, 10, 15, 20, 30, 60, 120)
    _B_GPU = (.001, .002, .003, .005, .0075, .01, .015, .02, .03, .05, .075, .1, .2)
    REQS = pc.Counter('tts_requests', 'Requests answered', ['route', 'status'])
    INFLIGHT = pc.Gauge('tts_requests_in_flight', 'Requests being answered', ['route'], multiprocess_mode='livesum')
    TTFB = pc.Histogram('tts_request_ttfb_seconds', 'Time to the first response byte', ['route'], buckets=_B_FAST)
    DUR = pc.Histogram('tts_request_duration_seconds', 'Time to the last response byte', ['route'], buckets=_B_LONG)
    AUDIO = pc.Counter('tts_audio_seconds', 'Seconds of audio the streaming stitcher emitted')
    CODEC_BATCHES = pc.Counter('tts_codec_batches', 'Codec decode batches run')
    CODEC_ROWS = pc.Counter('tts_codec_rows', 'Decodes (rows) in those batches')
    CODEC_TOKENS = pc.Counter('tts_codec_tokens', 'Speech tokens decoded')
    CODEC_SEC = pc.Histogram('tts_codec_batch_seconds', 'One codec batch, readback included', buckets=_B_GPU)
    CODEC_WAIT = pc.Histogram('tts_codec_queue_wait_seconds', 'Time a decode waited for the codec thread',
                              buckets=_B_GPU + (.3, .5, 1))
    DRAINING = pc.Gauge('tts_draining', '1 while this process is draining', multiprocess_mode='max')


def draining() -> bool:
    return os.path.exists(DRAIN_FLAG)


def codec_batch(rows: int, tokens: int, seconds: float, wait: float) -> None:
    if pc is None:
        return
    CODEC_BATCHES.inc()
    CODEC_ROWS.inc(rows)
    CODEC_TOKENS.inc(tokens)
    CODEC_SEC.observe(seconds)
    if wait >= 0:
        CODEC_WAIT.observe(wait)


def audio_seconds(s: float) -> None:
    if pc is not None:
        AUDIO.inc(s)


class _LMCollector:
    """Reads the native engine's counters at scrape time: nothing is added to its step loop."""

    def __init__(self, get_engine):
        self.get_engine = get_engine

    def collect(self):
        eng = self.get_engine()
        if eng is None:
            return
        from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily
        g = lambda n, d, v: GaugeMetricFamily(n, d, value=v)  # noqa: E731
        c = lambda n, d, v: CounterMetricFamily(n, d, value=v)  # noqa: E731
        yield g('tts_lm_running', 'Sequences generating', len(eng.running))
        yield g('tts_lm_waiting', 'Sequences queued for a row or KV pages', len(eng.waiting) + len(eng.inbox))
        yield g('tts_lm_kv_pages_free', 'Free KV-cache pages', len(eng.free_pages))
        yield g('tts_lm_kv_pages', 'KV-cache pages', eng.n_pages)
        yield g('tts_lm_alive', '1 while the engine thread runs', 1 if eng.alive else 0)
        yield c('tts_lm_steps', 'Engine steps', eng.n_steps)
        yield c('tts_lm_generation_tokens', 'Tokens generated', eng.n_tokens)
        yield c('tts_lm_prompt_tokens', 'Prompt tokens admitted', getattr(eng, 'n_prompt_tokens', 0))
        yield c('tts_lm_finished', 'Sequences finished (any reason)', getattr(eng, 'n_finished', 0))


_lm_collector = None


def register_lm(get_engine) -> None:
    """LM_BACKEND=native: expose the engine. Once per process."""
    global _lm_collector
    if pc is None or _lm_collector is not None:
        return
    _lm_collector = _LMCollector(get_engine)
    if not _MP:
        pc.REGISTRY.register(_lm_collector)


def render() -> bytes | None:
    """This process's exposition (every worker's, in multiprocess mode); None without prometheus_client."""
    if pc is None:
        return None
    DRAINING.set(1 if draining() else 0)
    if _MP:
        reg = pc.CollectorRegistry()
        multiprocess.MultiProcessCollector(reg)
        if _lm_collector is not None:
            reg.register(_lm_collector)
        return pc.generate_latest(reg)
    return pc.generate_latest()


def merge(parts: dict) -> bytes:
    """{component: exposition text} -> one exposition, every sample labelled component=<name>. The fused front ends
    use it to serve the core's metrics with their own: same metric names on both sides, so without the label one
    scrape would carry duplicate series."""
    from prometheus_client.parser import text_string_to_metric_families
    from prometheus_client.metrics_core import Metric
    from prometheus_client.samples import Sample
    fams = {}
    for comp, text in parts.items():
        for f in text_string_to_metric_families(text):
            m = fams.get(f.name)
            if m is None:
                m = fams[f.name] = Metric(f.name, f.documentation, f.type, f.unit)
            for x in f.samples:
                m.samples.append(Sample(x.name, {**x.labels, 'component': comp}, x.value, x.timestamp, x.exemplar))

    class _Static:
        def collect(self):
            return list(fams.values())
    reg = pc.CollectorRegistry(auto_describe=False)
    reg.register(_Static())
    return pc.generate_latest(reg)


def route_of(path: str) -> str | None:
    for r in _ROUTES:
        if path == r:
            return r
    return None


class MetricsMiddleware:
    """ASGI middleware: count, time and track the in-flight requests of the routes above. Time to first byte is the
    first body chunk, which for a streaming /v1/audio/speech is the first audio."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        route = route_of(scope.get('path', '')) if scope['type'] == 'http' and pc is not None else None
        if route is None:
            return await self.app(scope, receive, send)
        t0 = time.perf_counter()
        st = {'status': 500, 'first': None}
        INFLIGHT.labels(route).inc()

        async def _send(msg):
            if msg['type'] == 'http.response.start':
                st['status'] = msg['status']
            elif msg['type'] == 'http.response.body' and st['first'] is None and msg.get('body'):
                st['first'] = time.perf_counter()
                TTFB.labels(route).observe(st['first'] - t0)
            await send(msg)
        try:
            await self.app(scope, receive, _send)
        finally:
            INFLIGHT.labels(route).dec()
            REQS.labels(route, str(st['status'])).inc()
            DUR.labels(route).observe(time.perf_counter() - t0)
