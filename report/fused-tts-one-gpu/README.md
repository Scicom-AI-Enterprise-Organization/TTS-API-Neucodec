# Fused TTS on one GPU

**One B300 card now does what two did.** The TTS stack used to be a vLLM server for the LM (`tts-vllm`, one card) and
this API with NeuCodec (`tts-api`, another card). The fused server runs the LM on its own FlashInfer engine and NeuCodec
in **one process on one card**, behind the same API. On B300 it matches the two-card stack's throughput, answers sooner
at every load, and produces output that matches production on every route.

| | two cards (vLLM + tts-api) | **fused, one card** |
|---|---:|---:|
| GPUs | 2 | **1** |
| throughput c1 / c16 / c32 / c64, audio-s per s | 9.9 / 129.6 / 216.0 / 347.8 | **11.2 / 133.1 / 224.7 / 340.2** |
| time to first audio p50, c1 / c64 | 108 / 219 ms | **93 / 195 ms** |
| CER, 128 clips per side | 1.87 % | 1.90 % |
| MOS (SOTA-MOS), 128 clips per side | 2.833 | 2.838 |
| parity with production (deployed pod) | | **0 differences** |

Commits: `79845fb` (the feature), `832cfcd` (wan out of the core, merged `/metrics`). **In production on b300-bangkok
since 2026-12-21 ~17:50 MYT** (`speech/tts-api-fused`, node-4 GPU 0); the vLLM + tts-api pair is at replicas 0 for a
rollback, and its two cards are free. Measured on node-4 of
b300-bangkok (sm_103), the same eval lines and voice for every run. The two-card numbers are the best of two runs on the
same day, per concurrency; the fused ones are the best of the final configuration's two runs, per concurrency (`results/latency/lat-pinned-r*.json`,
`lat-2card-r*.json`).

- [How it works](#how-it-works)
- [How it got there, step by step](#how-it-got-there-step-by-step)
- [Final results](#final-results)
- [Quality](#quality)
- [How to serve it](#how-to-serve-it)
- [Settings](#settings)
- [Metrics](#metrics)
- [Graceful drain](#graceful-drain)
- [Files](#files)

## How it works

```
                 ┌──────────────── one pod, one GPU ────────────────────────────────────┐
  client ──HTTP──▶ front ends: uvicorn app.main --workers 4, LM_BACKEND=http, no CUDA    │
                 │   normalizer, prompts, interleave, stitching, formats, /metrics      │
                 │        │ /v1/completions (SSE, + speech_codes)   ▲ audio              │
                 │        ▼ /internal/decode  (int32 codes)         │ float32 PCM        │
                 │ core: uvicorn app.main --workers 1 on 127.0.0.1, LM_BACKEND=native   │
                 │   LM engine (app/lm_native)  ─┐ one CUDA context: nothing            │
                 │   NeuCodec decoder (graphs)  ─┘ time-slices the card                 │
                 └───────────────────────────────────────────────────────────────────────┘
```

- **The LM engine** (`app/lm_native/`): Qwen3 1.7B, continuous batching, paged KV. Decode attention is FlashInfer
  0.7.3's TRT-LLM kernel under CUDA graphs, one graph per batch size. Prefill runs batched under graphs too. A Triton
  kernel fuses q/k RMSNorm, RoPE and the KV-cache write. Sampling matches vLLM's for the fields tts-api sends
  (`temperature`, `repetition_penalty`, `max_tokens`; the checkpoint's generation_config sets no top-p or top-k).
- **Token ids go straight through.** The engine sends the speech codes as integers (`speech_codes` on each SSE
  delta), so nothing turns `<|s_N|>` into text and back.
- **The codec** decodes several streams' chunks in one batch. Chunks of different lengths go into one masked batch
  (`app/codec_masked.py`: GroupNorm, convolutions, attention and the ISTFT envelope all respect each row's length; exact
  in fp32). One CUDA graph per padded shape comes from one shared memory pool, and 120 shapes are captured at start.
- **Why two kinds of process.** One Python process cannot run the GPU loop and the per-request work of 64 streams: the
  GIL serialises them, and c64 reached 61-68 % of the two-card stack that way. So `python -m app.serve_fused` starts
  the core (all GPU work, one process) and four front-end workers (no CUDA) that hold every public route.

## How it got there, step by step

c64 throughput in audio-seconds per second on one card, against the two-card stack's 337.7 / 347.8. Each row is one
change on top of the previous one. Files are in `results/latency/`.

| # | change | c16 | c32 | c64 | gain | files |
|---|---|---:|---:|---:|---|---|
| 0 | first version: engine and codec in one process | 3.2 | 3.7 | | | `lat-native` |
| 1 | the batch collector waited on an event instead of polling every 100 µs | 118.3 | 152.2 | 157.4 | ×41 at c32 | `lat3-native` |
| 2 | codec CUDA graphs captured lazily, one per exact length | 83.6 | 170.8 | 221.5 | +41 % | `lat-lazy` |
| 3 | graphs for the common lengths captured at start | 112.6 | 164.5 | 235.4 | +6 % | `lat-prewarm` |
| 4 | engine: decode graphs, batched per-step delivery, prefill graphs | 129.6 | 207.6 | 236.2 | same c64, +26 % c32 | `lat-p64*`, `lat-final2` |
| 5 | speech codes passed as ids, no detokenise and regex | 117.9 | 182.3 | 232.2 | less CPU per token | `lat-opt1` |
| 6 | core + 4 front-end processes | 129.4 | 211.0 | 297.6 / 314.4 | +26-33 % | `lat-fused-r*` |
| 7 | one shared graph pool, every shape captured (memory 37.8 → 27.2 GB) | 127.5 | 202.9 | 275.7 / 294.4 | within noise, −10 GB | `lat-pool-r*` |
| 8 | mixed lengths in one masked codec batch, 120 graphs prewarmed | 128.4 | 208.1 | 305.4 / 311.5 | +4 % | `lat-masked-r*` |
| 9 | codec output copied to pinned memory and waited on with an event | 133.1 | 224.7 | 340.2 / 337.6 | +9 % | `lat-pinned-r*` |
| 10 | deployed image: wan's logging, tracing and metrics kept out of the core | | | 331.2 / 323.2 | p95 TTFB 314-490 → 223-264 ms | `lat-labwan*` |

What each step found:

1. **Polling cost more than the work.** The collector slept 100 µs between checks for new requests, and each check
   took the GIL from the GPU loop. A condition variable made it wait for an actual event. Most of the 40x gap came from here.
2. **CUDA graphs for the codec.** Launching the decoder's kernels one by one at batch 1-16 kept the GPU waiting on the
   CPU. Graphs capped at 32 shapes did worse (c64 184.6, `lat-lazy32`), because most lengths missed the cache.
3. **Capture at start.** The first run after a restart paid for capturing graphs mid-traffic. Every number from here
   on is the second or later run after a restart, unless marked cold. Without that rule, steps 4-5 looked worse than they were.
4. **Engine work.** The GIL switch interval had no effect (198-202 at 0.05-5 ms, `lat-si-*`). Handing the tokens of
   one step to the event loop in one callback did help (233.4, `lat-p64e`), and so did prefill graphs (271.1 at best, `lat-p64h`).
5. **Speech ids, not text.** The same throughput with less CPU per token, which step 6 then had to spare.
6. **Split the process.** With the API work in four front-end processes, the core spends its GIL on the GPU loop only.
   The first measurements of this step read 224.5, but those were cold runs; warm, it is 297.6-314.4.
7. **One memory pool.** 128 graphs with a pool each held 37.8 GB. One shared pool holds 294 graphs in 27.2 GB. This is
   safe because replays are serial and inputs and outputs live outside the pool: replays were bit-identical (`bench/codec_pool_test.py`).
8. **Masked batching.** A batch used to need equal lengths, so a mixed load ran as many small batches. With masks,
   rows of different lengths share one batch. Mixed with padding the decoder is not exact, because GroupNorm normalises
   over time, which is why it needs masks rather than padding. In fp32 it is exact (95-114 dB SNR against unbatched
   decoding); under TF32, which the app uses, it is 44-62 dB, the same as TF32's own noise against fp32 (55 dB).
9. **Pinned readback.** Each decoded chunk came back with a pageable `.cpu()`. That call blocks the calling thread,
   and in CUDA it also blocks other threads' CUDA calls, here the LM loop's: 0.83 ms per step on the LM's tail against
   0.04 ms alone. A pinned buffer, an event and a wait on that event alone took the tail back to 0.10 ms.
10. **The image's observability.** The production image has `wan` (JSON logs, OpenTelemetry, Prometheus); the lab
    did not. In the core, wan wrote a log line, a span per SSE send and metrics for every internal call. Without it in
    the core (the front ends keep it), the c64 tail is back near the lab's (p95 223-264 against 209-213 ms).

Tried and dropped: `LM_EMIT_EVERY=16` (313.4 / 313.7, no change), `OMP_NUM_THREADS=8` (no clear change; kept because it
cuts the core from 644 threads to 42), bucket widening of decode lengths (222 / 230, cold), a high-priority codec stream
(244, cold, no clear gain).

## Final results

Two-card stack (node-3 GPU 6 vLLM + GPU 7 tts-api, production flags) against the fused server on one card (node-4 GPU 0),
the same client, eval lines and voice (`TM_English_Normal`), rule normalizer, streamed PCM:

| concurrency | 1 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|
| two cards, audio-s/s (run 1 / run 2) | 9.7 / 9.9 | 36.2 / 37.1 | 67.5 / 68.3 | 124.0 / 129.6 | 203.3 / 216.0 | 337.7 / 347.8 |
| **fused**, audio-s/s (run 1 / run 2) | 11.2 / 11.2 | 40.6 / 40.6 | 72.9 / 73.1 | 131.2 / 133.1 | 224.7 / 223.7 | 340.2 / 337.6 |
| two cards, TTFB p50 ms (run 2) | 108 | 111 | 114 | 124 | 153 | 219 |
| **fused**, TTFB p50 ms (run 2) | 93 | 99 | 107 | 119 | 145 | 195 |
| two cards, TTFB p95 ms (run 2) | 114 | 133 | 125 | 146 | 185 | 300 |
| **fused**, TTFB p95 ms (run 2) | 94 | 106 | 133 | 142 | 157 | 213 |

The deployed pod (production env: LLM normalizer, wan) measured 11.2 / 40.1 / 73.2 / 130.7 / 222.5 audio-s/s at
c1-c32 (`lat-deployed.json`, image `79845fb`). With `832cfcd` and the rule normalizer, c64 ran at 308.2 / 339.0 audio-s/s,
TTFB p50 197 / 198 ms, p95 480 / 275 ms (`lat-deployed832-rule-c64-r*`). The c64 tail is noisier through the cluster
network than on localhost, and in the range of the two-card stack's 300-350 ms, which was measured without wan.
Production's 7-day peak was 5 concurrent sequences (p99 of 1-minute samples: 1), where the fused server is ahead on
every number. The card is 90-97 % busy at c64; the LM alone runs 362 steps/s, 23k
tokens/s at batch 64.

## Quality

**Intelligibility (CER).** 16 eval lines (English, Malay, code-switched) × 8 samples each from both servers. Each wav was
transcribed by the production STT endpoint (`bench/native_cer.py`, `results/quality/cer-prod-vs-fused.json`):

| | all | code-switched | English | Malay | over 20 % |
|---|---:|---:|---:|---:|---:|
| production (vLLM + tts-api) | 1.87 % | 1.92 % | 1.69 % | 2.09 % | 0 |
| fused | 1.90 % | 1.92 % | 1.65 % | 2.23 % | 0 |

The difference is within sampling noise: an earlier lab run of the fused server measured 1.83 % on 64 clips (`cer-fused.json`).

**Naturalness (MOS).** The same wavs as the CER run, scored by
[SOTA-MOS](https://github.com/Scicom-AI-Enterprise-Organization/SOTA-MOS) (`Scicom-intl/HighRateMOS-VoiceMOS2025`, the
three-backbone system) on the GPU (`bench/mos_score.py`, `results/quality/mos-sotamos.json`). The difference is paired
per eval line: the mean of its 8 samples on each side, then a bootstrap 95 % CI over the 16 lines.

| | clips | MOS mean | code-switched | English | Malay | vs production, paired | lines better / worse |
|---|---:|---:|---:|---:|---:|---|---|
| production (vLLM + tts-api) | 128 | 2.833 | 2.767 | 2.874 | 2.800 | | |
| **fused** (deployed config) | 128 | **2.838** | 2.803 | 2.873 | 2.804 | **+0.006, CI −0.018 … +0.029** | 9 / 7 |
| lab: vLLM + this app, split | 64 | 2.817 | 2.856 | 2.842 | 2.769 | −0.016, CI −0.048 … +0.016 | 7 / 9 |
| lab: native engine, one process | 64 | 2.837 | 2.751 | 2.883 | 2.804 | +0.004, CI −0.013 … +0.020 | 8 / 8 |
| lab: fused, masked + pinned | 64 | 2.837 | 2.744 | 2.881 | 2.809 | +0.004, CI −0.018 … +0.026 | 8 / 8 |

No difference: every CI spans zero and is narrower than ±0.05 MOS. SOTA-MOS scores on the AudioMOS 2025 mixed-rate scale,
where 24 kHz speech sits lower than 48 kHz, so the absolute level (≈2.8) is not comparable with MOS from other models;
the comparison is what counts.

**The LM matches vLLM's distribution.** Teacher-forced on the same tokens, the mean |Δ logprob| against vLLM was 0.0388
with the same top-1 token 93.6 % of the time. The Hugging Face reference against vLLM gives 0.0401 / 94.1 %, so the two
engines differ from each other no more than either differs from the reference.

**Parity with production** (`bench/parity_prod.py`, A = the serving tts-api, B = the deployed fused pod,
`results/quality/parity-deployed.log` for `79845fb`, `parity-deployed-832.log` for `832cfcd`): **0 differences** both times. The checks covered:
- the speaker list
- the normalizer in rule and spoken modes (12/12 each)
- the LLM normalizer: A vs B 12/12, A vs A 11/12 (the LLM's own run-to-run variation)
- token responses: normalized text, the LM prompt, response keys and `finish_reason` (24/24 each)
- interleave turns, stored state and delete
- every audio format and stream mode: status, content type, header names, WAV header, SSE event types
- errors (status and body), an unknown interleave id, and voice conversion

Audio itself differs run to run on both sides (sampling at temperature 0.6). Mean tokens per request were 341.9
against 339.0, and mean audio length 6.86-6.96 s on both.

## How to serve it

**Image.** It needs CUDA 13, torch with sm_103, FlashInfer 0.7.3 and Triton, plus this repo's requirements. On
b300-bangkok it is built FROM `vllm-openai:0.31.0-flashinfer-0.7.3-cu130` with those pinned, and installed with uv
because pip cannot resolve wan's OpenTelemetry pins. See b300-bangkok
`argocd/apps/dynamo-scicom-image/dockerfile-tts-api-fused.yaml`.

**Run.**

```bash
LM_MODEL=/data/hf/hub/models--Scicom-intl--...-2026-11-29/snapshots/4c7f3a4b...   # local dir or HF repo id
LM_MAX_MODEL_LEN=8192 FUSED_PORT=8000 \
CODEC_MASKED_BATCH=true CODEC_MASKED_PREWARM_T=768 CODEC_MASKED_MAX_ROWS=16 CUDA_GRAPH_LAZY=true OMP_NUM_THREADS=8 \
python -m app.serve_fused
```

Everything else is the usual tts-api env (speakers, normalizer, interleave store, OpenAI-compatible LLM for the
normalizer). `TTS_API` is not used: the launcher points the front ends at the core itself. The core is ready about 80 s
after start: NeuCodec and the VC encoder load, 120 codec graphs prewarm in about 35 s, then the LM loads in about 20 s.

**Kubernetes** (b300-bangkok `argocd/apps/speech/31-tts-api-fused.yaml`):

- one GPU (`nvidia.com/gpu: 1`); the core holds about 30 GB of it
- `startupProbe` and `readinessProbe` on `/ready` (503 while the core loads, and while draining); `livenessProbe` on
  `/health` (503 if the LM engine has died)
- `terminationGracePeriodSeconds: 120`, above the drain grace + timeout + 15 s
- `strategy: Recreate`, since the pod pins its card
- a Prometheus scrape of `/metrics` on the serving port
- no CPU or memory limits; `/dev/shm` as a memory emptyDir (the metrics, drain flag and interleave store live there)

## Settings

| env | default | what |
|---|---|---|
| `LM_BACKEND` | `http` | `native` = this engine in-process (the launcher sets it for the core) |
| `LM_MODEL`, `LM_REVISION` | | checkpoint dir or HF repo id, and revision |
| `LM_MAX_MODEL_LEN` | | maximum sequence length, as vLLM's `--max-model-len` |
| `LM_KV_GB` | | KV cache size; default from free memory |
| `LM_CUDA_GRAPH` | `true` | decode under CUDA graphs |
| `CODEC_MASKED_BATCH` | `false` | mixed-length masked codec batches (production: `true`) |
| `CODEC_MASKED_PREWARM_T` | `0` | capture masked graphs up to this many tokens at start (production: 768) |
| `CODEC_MASKED_MAX_ROWS` | `16` | rows per masked batch |
| `CODEC_PAD_TO` | `32` | pad masked batches to a multiple of this many tokens |
| `CODEC_MERGE` | `true` | merge equal-length chunks when masked batching is off |
| `CUDA_GRAPH_SHARED_POOL` | `true` | one memory pool for every codec graph |
| `CODEC_STREAM_PRIORITY` | `-1` | priority of the codec's CUDA stream |
| `FUSED_PORT` / `FUSED_HOST` | `9091` / `0.0.0.0` | public port |
| `FUSED_CORE_PORT` | `9100` | the core's port on 127.0.0.1 |
| `FUSED_WORKERS` | `4` | front-end workers |
| `FUSED_DRAIN_GRACE_S` / `FUSED_DRAIN_TIMEOUT_S` | `5` / `90` | see [Graceful drain](#graceful-drain) |
| `FUSED_CORE_START_TIMEOUT_S` | `900` | give up if the core is not ready by then |
| `FUSED_KEEP_ALIVE_S` | `75` | uvicorn keep-alive |
| `FUSED_ACCESS_LOG` | `false` | uvicorn's own access log (wan already logs each request as JSON) |

The launcher starts the core with wan's request log, tracing and http metrics off (`ENABLE_REQUEST_LOG=false`,
`ENABLE_PROMETHEUS_METRICS=false`, `TRACE_EXCLUDE_URLS=.`): its only callers are the front ends, which keep all three.

## Metrics

`GET /metrics` on the public port serves the front ends' series (all workers, multiprocess mode), wan's `http_*`
series, and the core's, each labelled `component="frontend"` or `component="core"`. wan's own exposition is at `/metrics/wan`.

| series | what |
|---|---|
| `tts_requests_total{route,status}` | requests per public / internal route |
| `tts_requests_in_flight{route}` | requests running now |
| `tts_request_ttfb_seconds{route}` | time to the first body byte (first audio when streaming) |
| `tts_request_duration_seconds{route}` | whole request |
| `tts_audio_seconds_total` | audio produced |
| `tts_codec_batches_total`, `tts_codec_rows_total`, `tts_codec_tokens_total` | codec batching |
| `tts_codec_batch_seconds`, `tts_codec_queue_wait_seconds` | codec time per batch, and wait before it |
| `tts_lm_running`, `tts_lm_waiting` | sequences decoding / queued |
| `tts_lm_kv_pages_free`, `tts_lm_kv_pages` | KV cache use |
| `tts_lm_steps_total`, `tts_lm_generation_tokens_total`, `tts_lm_prompt_tokens_total`, `tts_lm_finished_total` | engine counters |
| `tts_lm_alive` | 0 if the engine thread has died (`/health` answers 503 then) |
| `tts_draining` | 1 while draining |

## Graceful drain

On SIGTERM the launcher creates the drain flag, so every `/ready` answers 503 and the endpoints controller takes the pod
out of its Services. It keeps serving for `FUSED_DRAIN_GRACE_S`, then stops the front ends, which finish the requests in
flight for up to `FUSED_DRAIN_TIMEOUT_S`. Only then does it stop the core, so no stream loses its LM or codec
mid-sentence. If either process dies, the launcher stops the other and exits 1, and the kubelet restarts the container.

Tested with `bench/drain_test.py`: 16 streams in flight at SIGTERM all finished whole (10-11 s of audio each). `/ready`
answered 503 for the whole grace window, the front ends stopped before the core, and the GPU was released.

## Files

| | |
|---|---|
| `app/lm_native/` | the LM engine: `engine.py` (scheduler, KV pages, graphs, sampling), `model.py`, `kernels.py` (Triton) |
| `app/codec_masked.py` | masked mixed-length NeuCodec decoding |
| `app/serve_fused.py` | the launcher: core, front ends, drain |
| `app/metrics.py` | Prometheus metrics, multiprocess merge, the LM collector |
| `bench/latency_bench.py` | throughput and TTFB ladder (`--mode` sets the normalizer per request) |
| `bench/native_cer.py`, `bench/mos_score.py` | CER through an STT endpoint; MOS with SOTA-MOS |
| `bench/parity_prod.py` | every route and format, serving vs candidate |
| `bench/drain_test.py` | streams in flight across a SIGTERM |
| `bench/native_lm_logprobs.py`, `bench/codec_masked_test*.py`, `bench/codec_pool_test.py` | engine and codec equivalence |
| `results/latency/` | every ladder above (JSON + log) |
| `results/quality/` | CER, MOS, parity |
| `results/knobs/` | the env files of the lab runs (`e-deploy.env` is the production set) |
