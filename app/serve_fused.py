"""Serve TTS on ONE GPU: the LM and NeuCodec in one core process, the API in N front-end workers.

    python -m app.serve_fused            # env as for app.main, plus the FUSED_* settings below

    core        uvicorn app.main:app --workers 1 on 127.0.0.1:$FUSED_CORE_PORT, LM_BACKEND=native: the LM engine
                (app/lm_native) and the codec share one CUDA context, so nothing time-slices the card. It answers
                /v1/completions (vLLM-shaped, plus `speech_codes`), /internal/decode, /internal/encode and /metrics,
                to localhost only.
    front ends  uvicorn app.main:app --workers $FUSED_WORKERS on $FUSED_HOST:$FUSED_PORT, LM_BACKEND=http,
                TTS_API and CODEC_URL = the core: every public route (normalizer, prompts, interleave, stitching,
                formats). No CUDA here. /metrics serves theirs and the core's (label component).

Why two kinds of process: one Python process cannot do both the GPU loop and the per-request work at 64 streams; the
GIL serialises them (measured: c64 at 61-68% of the two-GPU stack in one process, 99-100% split this way).

Lifecycle, for a Kubernetes Deployment:
  start   the core first (weights, KV cache, CUDA graphs: ~1 min), the front ends once the core's /ready answers 200.
  drain   on SIGTERM (or SIGINT): create DRAIN_FLAG so every /ready answers 503, keep serving FUSED_DRAIN_GRACE_S
          (default 5 s; the endpoints controller takes the pod out of the Service), then SIGTERM the front ends:
          uvicorn stops accepting and lets the requests in flight finish, up to FUSED_DRAIN_TIMEOUT_S (default 90 s).
          The core gets its SIGTERM only after every front end has exited, so no stream loses its LM or codec
          mid-sentence. terminationGracePeriodSeconds must exceed grace + timeout + ~15 s.
  failure either side exits: stop the other, exit 1; the kubelet restarts the container.
"""
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

E = os.environ
CORE_PORT = int(E.get('FUSED_CORE_PORT', '9100'))
PORT = int(E.get('FUSED_PORT', E.get('PORT', '9091')))
HOST = E.get('FUSED_HOST', '0.0.0.0')
WORKERS = int(E.get('FUSED_WORKERS', '4'))
GRACE = float(E.get('FUSED_DRAIN_GRACE_S', '5'))
TIMEOUT = float(E.get('FUSED_DRAIN_TIMEOUT_S', '90'))
CORE_START_TIMEOUT = float(E.get('FUSED_CORE_START_TIMEOUT_S', '900'))
DRAIN_FLAG = E.get('DRAIN_FLAG', '/dev/shm/tts-api-draining')
PROM_DIR = E.get('FUSED_PROMETHEUS_DIR', '/dev/shm/tts-api-prom')
CORE = f'http://127.0.0.1:{CORE_PORT}'


def log(msg):
    print(f'serve_fused: {msg}', flush=True)


def uvicorn(port, host, workers, env, graceful):
    cmd = [sys.executable, '-m', 'uvicorn', 'app.main:app', '--host', host, '--port', str(port),
           '--workers', str(workers), '--timeout-keep-alive', E.get('FUSED_KEEP_ALIVE_S', '75'),
           '--timeout-graceful-shutdown', str(int(graceful))]
    if E.get('FUSED_ACCESS_LOG', 'false').lower() != 'true':
        cmd.append('--no-access-log')
    return subprocess.Popen(cmd, env=env)


def ok(url):
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


def stop(p, timeout, name):
    if p is None or p.poll() is not None:
        return
    log(f'stopping {name} (pid {p.pid}), up to {timeout:.0f} s')
    p.send_signal(signal.SIGTERM)
    try:
        p.wait(timeout)
    except subprocess.TimeoutExpired:
        log(f'{name} still up after {timeout:.0f} s: killing')
        p.kill()
        p.wait()


def main():
    if os.path.exists(DRAIN_FLAG):
        os.remove(DRAIN_FLAG)
    shutil.rmtree(PROM_DIR, ignore_errors=True)
    os.makedirs(PROM_DIR)

    core_env = {**E, 'LM_BACKEND': 'native'}
    for k in ('CODEC_URL', 'PROMETHEUS_MULTIPROC_DIR'):
        core_env.pop(k, None)
    core_env.setdefault('INTERLEAVE_STORE_DIR', '/dev/shm/tts-api-core')   # the core never commits turns
    # wan (JSON logs, OTel, Prometheus) stays on the front ends, which see every public request. In the core its
    # per-request work (an access-log line, a span wrapping every SSE send, http_* metrics) runs for each internal
    # /v1/completions stream and every /internal/decode chunk, in the one process the GPU loop shares a GIL with:
    # measured c64 TTFB p95 209-213 ms without wan, 314-490 ms with it. The core keeps wan's JSON logging and its
    # own /metrics (app/metrics.py, merged by the front ends under component=core).
    core_env.update({'ENABLE_REQUEST_LOG': 'false', 'ENABLE_PROMETHEUS_METRICS': 'false', 'TRACE_EXCLUDE_URLS': '.'})
    # CUDA_VISIBLE_DEVICES empty: the front ends cannot open a CUDA context even by accident (each would cost
    # ~500 MB of the card and time-slice it against the core)
    fe_env = {**E, 'LM_BACKEND': 'http', 'TTS_API': CORE, 'CODEC_URL': CORE, 'PROMETHEUS_MULTIPROC_DIR': PROM_DIR,
              'CUDA_VISIBLE_DEVICES': ''}

    state = {'stopping': False}

    def on_signal(signum, _frame):
        if state['stopping']:
            return
        state['stopping'] = True
        log(f'signal {signum}: draining')

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    core = uvicorn(CORE_PORT, '127.0.0.1', 1, core_env, TIMEOUT + 10)
    log(f'core starting (pid {core.pid}) on {CORE}')
    t0 = time.time()
    while not ok(f'{CORE}/ready'):
        if core.poll() is not None:
            log(f'core exited with {core.returncode} while starting')
            sys.exit(1)
        if state['stopping'] or time.time() - t0 > CORE_START_TIMEOUT:
            stop(core, 30, 'core')
            sys.exit(0 if state['stopping'] else 1)
        time.sleep(1)
    log(f'core ready in {time.time() - t0:.0f} s; starting {WORKERS} front ends on {HOST}:{PORT}')
    fe = uvicorn(PORT, HOST, WORKERS, fe_env, TIMEOUT)

    code = 0
    while not state['stopping']:
        if core.poll() is not None:
            log(f'core exited with {core.returncode}')
            code = 1
            break
        if fe.poll() is not None:
            log(f'front ends exited with {fe.returncode}')
            code = 1
            break
        time.sleep(0.5)

    if state['stopping']:
        open(DRAIN_FLAG, 'w').close()
        log(f'/ready now 503; serving {GRACE:.0f} s more while the endpoints update')
        time.sleep(GRACE)
    stop(fe, TIMEOUT + 10, 'front ends')
    stop(core, 30, 'core')
    log('stopped')
    sys.exit(code)


if __name__ == '__main__':
    main()
