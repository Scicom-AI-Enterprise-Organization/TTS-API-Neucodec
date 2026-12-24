import os
import logging

# What this deployment serves, returned by GET /: set it to the commit the image was built from.
# The Dockerfile bakes it in with `--build-arg VERSION=$(git rev-parse --short HEAD)`; a VERSION
# set in the deployment overrides that.
VERSION = os.environ.get('VERSION', '').strip()

TTS_API = os.environ.get('TTS_API', 'http://tts-engine:9093')
if '/v1/completions' not in TTS_API:
    TTS_API = TTS_API + '/v1/completions'
TTS_API_KEY = os.environ.get('TTS_API_KEY', '')
MODEL_NAME = os.environ.get('MODEL_NAME', 'TTS-model')

# --- where speech tokens come from ---------------------------------------------------------
#   http       (default) a separate vLLM server at TTS_API, as deployed.
#   inprocess  this process loads the LM with vLLM's async engine and streams tokens from it
#              (app/lm_inprocess.py): one process per GPU or TP group, no second server or port.
#              Everything after the LM (interleave, stitcher, loudness, fade-in) is the same code
#              either way, so a checkpoint can be judged through the serving path from one
#              process. ⚠ Run it with ONE uvicorn worker: every worker loads its own engine.
#              bench/serve_inprocess.py launches it on chosen GPUs and a free port.
#   native     this process runs the LM on its own engine (app/lm_native/: torch + FlashInfer, continuous
#              batching, CUDA graphs, vLLM's sampling), no vLLM at all: the LM and the codec on one card in
#              one process. ⚠ ONE uvicorn worker, as for inprocess.
LM_BACKEND = os.environ.get('LM_BACKEND', 'http').strip().lower()
if LM_BACKEND not in ('http', 'inprocess', 'native'):
    raise ValueError(f"LM_BACKEND must be 'http', 'inprocess' or 'native', got {LM_BACKEND!r}")
LM_MODEL = os.environ.get('LM_MODEL', '')                     # local dir or HF repo id
if LM_BACKEND in ('inprocess', 'native') and not LM_MODEL:
    raise ValueError(f'LM_BACKEND={LM_BACKEND} needs LM_MODEL (a checkpoint dir or HF repo id)')
LM_REVISION = os.environ.get('LM_REVISION', '')                # native: HF revision of LM_MODEL ('' = main)
LM_KV_GB = float(os.environ.get('LM_KV_GB', '16'))             # native: KV cache size, GiB
LM_PREFILL_BUDGET = int(os.environ.get('LM_PREFILL_BUDGET', '8192'))  # native: prompt tokens per step
LM_CUDA_GRAPH = os.environ.get('LM_CUDA_GRAPH', 'true').lower() == 'true'  # native: decode CUDA graphs
# Fused, with several front ends (see app/fused.py): ONE core process owns the GPU (LM_BACKEND=native: the LM engine
# AND NeuCodec in one CUDA context, so nothing time-slices the card) and serves /v1/completions (vLLM-shaped, plus
# `speech_codes`) and /internal/decode|encode; N front-end workers run everything else (HTTP, normalizer, prompts,
# stitching) with LM_BACKEND=http TTS_API=<core> and CODEC_URL=<core>. CODEC_URL set = this process is a front end:
# no codec, no GPU; decode and encode go to the core. Empty = the codec is in this process, as always.
CODEC_URL = os.environ.get('CODEC_URL', '').rstrip('/')
# CODEC_MERGE: the codec compute thread merges every queued decode of the same token length into one batch (up to
# MAX_BATCH_SIZE rows) before running it. See _merge_by_length in app/main.py.
CODEC_MERGE = os.environ.get('CODEC_MERGE', 'true').lower() == 'true'
CODEC_STREAM_PRIORITY = int(os.environ.get('CODEC_STREAM_PRIORITY', '-1'))  # see h2d_stream in app/main.py
CUDA_GRAPH_SHARED_POOL = os.environ.get('CUDA_GRAPH_SHARED_POOL', 'true').lower() == 'true'  # see CUDAGraphsWrapper.wrap
# CODEC_MASKED_BATCH: the codec compute thread merges every queued decode, of ANY lengths, into padded batches decoded
# with app/codec_masked.py, which masks each row to its own length (exact in fp32; TF32 noise otherwise, as the stock
# decode has). Rows are padded to a multiple of CODEC_PAD_TO tokens and batches to a power of two up to
# CODEC_MASKED_MAX_ROWS, so a few CUDA graphs cover every shape; CODEC_MASKED_PREWARM_T captures them at startup for
# lengths up to that many tokens (0 = capture lazily, on first use).
CODEC_MASKED_BATCH = os.environ.get('CODEC_MASKED_BATCH', 'false').lower() == 'true'
CODEC_PAD_TO = int(os.environ.get('CODEC_PAD_TO', '32'))
CODEC_MASKED_MAX_ROWS = int(os.environ.get('CODEC_MASKED_MAX_ROWS', '16'))
CODEC_MASKED_PREWARM_T = int(os.environ.get('CODEC_MASKED_PREWARM_T', '0'))
# CODEC_DECODE_BUCKETS: decode lengths (tokens) a streaming window is widened to, by taking more real past tokens on
# its left, so every decode is one of a few shapes: prewarmed graphs (CUDA_GRAPH_PREWARM = the same list) and
# same-length merging (CODEC_MERGE). Without it each request's last window has its own length and decodes eagerly.
CODEC_DECODE_BUCKETS = sorted(int(t) for t in os.environ.get('CODEC_DECODE_BUCKETS', '').replace(',', ' ').split())
# native: Python's GIL switch interval while the engine runs, in seconds. The engine thread drops the GIL while it
# waits on the GPU each step, and taking it back from a busy event loop waits up to the switch interval (default
# 5 ms) EVERY step: at 64 streams that, not the GPU, capped the LM at ~240 steps/s. 0 = leave Python's default.
LM_SWITCH_INTERVAL = float(os.environ.get('LM_SWITCH_INTERVAL', '0.0002'))
LM_TENSOR_PARALLEL_SIZE = int(os.environ.get('LM_TENSOR_PARALLEL_SIZE', '1'))
LM_GPU_MEMORY_UTILIZATION = float(os.environ.get('LM_GPU_MEMORY_UTILIZATION', '0.3'))
LM_DTYPE = os.environ.get('LM_DTYPE', 'bfloat16')
LM_ENFORCE_EAGER = os.environ.get('LM_ENFORCE_EAGER', 'false').lower() == 'true'
# '' = vLLM's default, as the served engine runs. Cap it (64) if sampler warmup OOMs: the
# speech-token vocab is ~217K (see CLAUDE.md gotchas).
LM_MAX_NUM_SEQS = int(os.environ.get('LM_MAX_NUM_SEQS') or 0) or None
# The served engine relabels the checkpoint (vllm-tts-1020: --hf-overrides architectures);
# '' sends none.
LM_HF_OVERRIDES = os.environ.get('LM_HF_OVERRIDES', '{"architectures": ["Qwen3ForCausalLM"]}')
DEFAULT_SPEAKER = os.environ.get('DEFAULT_SPEAKER', 'husein')
SPEAKERS = os.environ.get('SPEAKERS', 'husein,idayu')
# 0.6 is what the Whisper-CER guardrail and all bench results were measured at;
# higher temperatures also increase utterance-to-utterance loudness/prosody variance.
DEFAULT_TEMPERATURE = float(os.environ.get('DEFAULT_TEMPERATURE', '0.6'))
DEFAULT_REPETITION_PENALTY = float(os.environ.get('DEFAULT_REPETITION_PENALTY', '1.15'))
DEFAULT_MAX_TOKENS = int(os.environ.get('DEFAULT_MAX_TOKENS', '3072'))
# 2.0 => first decode window = 100 tokens = 2.0s of audio.
DEFAULT_PLAYBACK_SPEED = float(os.environ.get('DEFAULT_PLAYBACK_SPEED', '2.0'))
DEFAULT_PLAYBACK_OVERLAP_SPEED = float(os.environ.get('DEFAULT_PLAYBACK_OVERLAP_SPEED', '0.2'))
# Speaking rate: 1.0 = as generated, 1.3 = 30% faster, 0.8 = slower. Pitch-preserving WSOLA
# time stretch applied to the decoded PCM stream (app/timestretch.py); the LM itself has no
# rate control. Requests override it with `speaking_rate` (alias `speed`), range 0.5-2.0.
DEFAULT_SPEAKING_RATE = float(os.environ.get('DEFAULT_SPEAKING_RATE', '1.0'))
# Request-level normalization defaults (overridable per request). DEFAULT_NORMALIZER_MODE
# must be 'rule' (legacy pipeline), 'llm' or 'spoken' (rule-based replica of the LLM,
# app/spoken_normalizer) -- validated against NormalizerMode in app/main.py at import.
DEFAULT_NORMALIZE_MALAYSIAN = os.environ.get('DEFAULT_NORMALIZE_MALAYSIAN', 'false').lower() == 'true'
DEFAULT_NORMALIZER_MODE = os.environ.get('DEFAULT_NORMALIZER_MODE', 'rule')
# Streaming stitcher: overlap-add with context-primed windows + a raised-cosine
# crossfade at every chunk boundary, to remove the boundary 'snap'/click. The
# NeuCodec decoder is non-causal (bidirectional attention + conv + ISTFT 'same'
# padding), so each chunk decoded in isolation has different edge context; a hard
# splice of two such chunks clicks. Set STREAM_CROSSFADE=false for the old hard-cut
# behaviour. CROSSFADE_MS is the blend width (bounded to the context/chunk size).
STREAM_CROSSFADE = os.environ.get('STREAM_CROSSFADE', 'true').lower() == 'true'
CROSSFADE_MS = float(os.environ.get('CROSSFADE_MS', '12.0'))
# The served audio is the codec's output as decoded (2026-12-23): no loudness gain, no limiter and
# no fade-in unless a deployment or a request asks for one. The two knobs below are the
# post-processing that used to be on by default. On production's model (72 takes per arm,
# the default voice) the loudness gain averaged +1.1 dB and pushed the peaks of 41 of 72
# utterances into its tanh limiter; as decoded, 11 of 72 touch full scale (longest flat run 3
# samples) and takes of one text sit 2.7 dB apart (median; 1.3 dB with the gain).
#
# Streaming loudness normalization (off by default): the LM's sampled speech tokens carry
# loudness, so utterance level varies run-to-run. With it on, the crossfade stitcher keeps a
# running active-RMS estimate over the utterance's emitted audio and applies a gain toward
# TARGET_RMS_DB, slewed by <=GAIN_SLEW_DB per chunk (first chunk jumps straight to the
# estimate) and clamped to +/-MAX_GAIN_DB, then rounds peaks above 0.85 with a tanh soft knee.
# Requests turn it on with `stream_normalize: true`.
STREAM_NORMALIZE = os.environ.get('STREAM_NORMALIZE', 'false').lower() == 'true'
# Raised-cosine fade-in over the first FADE_IN_MS of every response (app/fade.py), off by
# default (0). ~5-7% of requests start mid-waveform because the LM's first tokens are already
# voiced, and can open on a click; FADE_IN_MS=10 removes it (bench/FADE_IN.md).
FADE_IN_MS = float(os.environ.get('FADE_IN_MS', '0'))
# Growing decode windows for the crossfade stitcher: the first chunk stays at
# chunk_size (TTFB unchanged), each next window is chunk_size * GROWTH^k, capped at
# STREAM_MAX_CHUNK_S seconds. Bigger windows decode closer to the one-shot result
# (the non-causal decoder tilts/ripples the envelope ~0.7-1.5 dB in small windows).
# Set STREAM_CHUNK_GROWTH=1.0 for the old fixed-size behaviour. Note: big windows
# need the LM to stay ahead of playback; the ~10x-realtime vLLM easily does.
STREAM_CHUNK_GROWTH = float(os.environ.get('STREAM_CHUNK_GROWTH', '2.0'))
STREAM_MAX_CHUNK_S = float(os.environ.get('STREAM_MAX_CHUNK_S', '10.0'))
# Past-token context included in every decode window (sliced off after decode).
# Past tokens are already generated, so unlike the future/right context
# (playback_overlap_speed) this costs no latency, only a bigger decode — and it
# gives the non-causal decoder real history, pulling each window's interior
# toward the one-shot result. Seconds of audio (x50 = tokens).
STREAM_PAST_CONTEXT_S = float(os.environ.get('STREAM_PAST_CONTEXT_S', '3.0'))
# Seconds of ACTIVE (voiced) audio the loudness estimate collects before the gain locks.
# Raising it to 2.0 was tried on the theory that locking at 1.0 s locks on the loudest
# second (speech declines; every arm opens 1.2-2.2 dB above its own body) and so
# under-gains short chunks by a length-dependent amount. Measured on 360 chunked
# utterances per setting (bench/PITCH_TONE_AB.md): chunk-to-chunk level sd inside one
# reply was 1.19 dB at 1.0 s and 1.18 dB at 2.0 s -- a wash. Left at 1.0 s, which is
# also the faster lock. The knob stays because it is the obvious thing to try again if
# the decode windows change.
NORM_LOCK_S = float(os.environ.get('NORM_LOCK_S', '1.0'))
# Carry the loudness estimate across the chunks of one `interleave_id`: chunk N+1 would
# normalize against the reply's accumulated active-RMS instead of its own first second
# (app/interleave.py Turn.sq/nsamp/peak). `bench/INTERLEAVE_AB.md` proposed this; it is
# implemented, measured and DEFAULT OFF because it makes the thing it was meant to fix
# WORSE -- chunk-to-chunk level sd 1.19 dB -> 1.45 dB, and replies carrying a >3 dB step
# 29% -> 52% (360 utterances per arm). The reason is now clear: seeding from history is
# a shared gain by another name, and a shared gain preserves each chunk's own deviation
# instead of correcting it -- exactly what running with no gain at all (sd 1.87 dB) does,
# only less so. Per-chunk normalization is the right design. Keep the code so nobody
# rebuilds the idea from the doc; do not turn it on without re-measuring.
STREAM_NORMALIZE_CARRY = os.environ.get('STREAM_NORMALIZE_CARRY', 'false').lower() == 'true'
TARGET_RMS_DB = float(os.environ.get('TARGET_RMS_DB', '-16.0'))
MAX_GAIN_DB = float(os.environ.get('MAX_GAIN_DB', '12.0'))
GAIN_SLEW_DB = float(os.environ.get('GAIN_SLEW_DB', '1.0'))
# Batches concurrent decode calls; essential under concurrency and free at
# concurrency 1 (a batch of one), so on by default.
DYNAMIC_BATCHING = os.environ.get('DYNAMIC_BATCHING', 'true').lower() == 'true'
MICROSLEEP = float(os.environ.get('MICROSLEEP', '1e-4'))
MAX_BATCH_SIZE = int(os.environ.get('MAX_BATCH_SIZE', '16'))
# Upper bound on how long a request waits for its decode/encode future to resolve.
# Without it, a wedged worker thread turns every in-flight and future request into a
# permanent silent hang; with it the request fails loudly and the service stays usable.
# Set to 0 to disable the timeout.
BATCH_TIMEOUT = float(os.environ.get('BATCH_TIMEOUT', '120'))
CUDA_GRAPH_BATCH = eval(os.environ.get('CUDA_GRAPH_BATCH', '[]'))
# CUDA_GRAPH_PREWARM: exact decode lengths (TOKENS, not seconds) whose graphs are captured at startup for every batch
# size 1..MAX_BATCH_SIZE, into the same cache CUDA_GRAPH_LAZY fills. Exact shapes, so no padding (unlike
# CUDA_GRAPH_BATCH). The streaming window schedule makes nearly every decode one of a few lengths: with the defaults
# 47 (first window), 121 and 269 tokens were 84% of 1,650 decodes, so prewarming them keeps captures off the serving
# path. Only with CUDA_GRAPH_LAZY=true. Empty = off.
CUDA_GRAPH_PREWARM = [int(t) for t in os.environ.get('CUDA_GRAPH_PREWARM', '').replace(',', ' ').split()]
"""
Empty = eager decode. On CUDA, enabling buckets is the single biggest codec win (~1.7x).
Buckets are seconds x50 tokens and must cover the decode window sizes: with growing
windows + past context they reach STREAM_MAX_CHUNK_S + STREAM_PAST_CONTEXT_S (~13.5s);
oversize shapes silently fall back to eager. Nice value:
[0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 13.5]
"""
TORCH_COMPILE = os.environ.get('TORCH_COMPILE', 'false').lower() == 'true'

# LLM-based text normalizer (mode="llm" on /v1/audio/normalize and TTS requests):
# any OpenAI-compatible /chat/completions endpoint. Note OPENAI_MODEL_NAME is
# deliberately separate from MODEL_NAME (the TTS model served by vLLM).
# Empty OPENAI_BASE_URL disables llm mode (requests get a 400).
OPENAI_BASE_URL = os.environ.get('OPENAI_BASE_URL', '').rstrip('/')
OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY', '')
OPENAI_MODEL_NAME = os.environ.get('OPENAI_MODEL_NAME', '')
# Bounds how long a TTS request can stall on a hung LLM-normalizer endpoint before
# the rule-based fallback kicks in (normalize calls measure 1-2s in practice).
OPENAI_TIMEOUT = float(os.environ.get('OPENAI_TIMEOUT', '10'))
# Skip the LLM normalizer round trip (~0.55 s, all of it TTFB) when the pre-normalized
# text has nothing it could rewrite: no digit, symbol, dotted/ALL-CAPS token or known
# abbreviation (app/llm_normalizer.py needs_normalization). On such text the LLM returns
# its input unchanged, so the output is identical either way. false = always call it.
LLM_NORMALIZER_SKIP_PLAIN = os.environ.get('LLM_NORMALIZER_SKIP_PLAIN', 'true').lower() == 'true'
# In mode=llm, run the spoken (rule) normalizer first and only call the LLM when it left
# something unspeakable behind (a digit, a symbol, a dotted token -- see has_unspoken). The
# rules agree with the LLM on ~85% of sentences verbatim and never leave a digit unread
# (bench/normalizer_agreement.py), so with this on the LLM is reached almost never and the
# ~0.55 s round trip disappears from TTFB; off by default because it changes what mode=llm
# produces on the sentences where the two differ.
LLM_NORMALIZER_RULE_FIRST = os.environ.get('LLM_NORMALIZER_RULE_FIRST', 'false').lower() == 'true'
DEBUG_AUDIO = os.environ.get('DEBUG_AUDIO', 'false').lower() == 'true'
SENTRY_DSN = os.environ.get('SENTRY_DSN', '')

# Interleaved generation, keyed by the `interleave_id` field (aliases `request_id` /
# `context_id`, or the X-Interleave-Id / X-Context-Id header) on /v1/audio/speech -- see
# app/interleave.py. Requests sharing an id are prompted with the previous turns' text +
# speech tokens, in the interleaved document format the LM was trained on, so an agent
# that cuts its reply into sentence-sized TTS calls (LiveKit) gets one continuous prosody
# instead of a cold start at every chunk. Requests without an id are untouched.
#   INTERLEAVE_STORE: 'file' (default) = one small JSON per id in INTERLEAVE_STORE_DIR,
#     shared by every uvicorn worker on the host; 'memory' = this process only;
#     'off' = ignore ids entirely.
#   INTERLEAVE_STORE_DIR: '' = /dev/shm/tts-interleave (RAM) when /dev/shm exists, else
#     $TMPDIR/tts-interleave. Must be the same directory for all workers.
#   MAX_RETAIN_INTERLEAVE: how many previous turns are retained per id and put in the
#     prompt (the request field `max_retain_interleave` may ask for fewer; more than this
#     has no effect, the store keeps no more). 0 = no turn limit, seconds only.
#   INTERLEAVE_MAX_S: second cap, in seconds of previous speech tokens (x50). Bounds a
#     long previous utterance that would otherwise eat the LM window on its own.
#   INTERLEAVE_TTL_S: idle seconds after which an id's history is dropped.
#   INTERLEAVE_MIN_GEN_TOKENS: generation room the history may never squeeze below; past
#     that the request's max_tokens is clamped instead (vLLM rejects prompt+max_tokens >
#     LM_MAX_MODEL_LEN with a 400 rather than truncating).
#   LM_MAX_MODEL_LEN: the LM server's --max-model-len (vllm.yaml: 4096).
INTERLEAVE_STORE = os.environ.get('INTERLEAVE_STORE', 'file')
INTERLEAVE_STORE_DIR = os.environ.get('INTERLEAVE_STORE_DIR', '')
MAX_RETAIN_INTERLEAVE = int(os.environ.get('MAX_RETAIN_INTERLEAVE', '5'))
INTERLEAVE_MAX_S = float(os.environ.get('INTERLEAVE_MAX_S', '20'))
INTERLEAVE_TTL_S = float(os.environ.get('INTERLEAVE_TTL_S', '600'))
INTERLEAVE_MIN_GEN_TOKENS = int(os.environ.get('INTERLEAVE_MIN_GEN_TOKENS', '1000'))
LM_MAX_MODEL_LEN = int(os.environ.get('LM_MAX_MODEL_LEN', '4096'))
# If the LM, prompted with history, stops before a text-proportional minimum of speech
# tokens (it "decided the utterance was over"), regenerate that chunk without history
# instead of returning near-silence. Costs one extra LM call on those chunks only.
INTERLEAVE_FALLBACK = os.environ.get('INTERLEAVE_FALLBACK', 'true').lower() == 'true'

# Hot-path OpenTelemetry spans: how long a request spent queued in dynamic batching,
# waiting on vLLM, and inside the codec decode. On by default (~19 spans per request), but
# only when something will actually collect them -- both this AND an exporter are needed.
# With no exporter the SDK builds every span and drops it, ~292us of CPU per request for
# nothing (measured; see README "Without OTLP_ENDPOINT"), so the gate below turns the
# whole thing into a shared nullcontext / no-op instead. Also degrades to off by itself if
# opentelemetry is not installed. The rest of the tracing config (SERVICE_NAME, OTLP_*,
# TRACING_SAMPLE) belongs to wan.
ENABLE_TRACING_SPANS = os.environ.get('ENABLE_TRACING_SPANS', 'true').lower() == 'true'
# What counts as "something will collect them". OTLP_ENDPOINT / JAEGER_HOST /
# ENABLE_CONSOLE_SPAN_EXPORTER are wan's variables, read here only to make
# this decision; OTEL_EXPORTER_OTLP_* are the OpenTelemetry standard names, honoured so an
# auto-instrumented deployment is not silently un-traced.
TRACING_EXPORTER_CONFIGURED = bool(
    os.environ.get('OTLP_ENDPOINT', '')
    or os.environ.get('OTEL_EXPORTER_OTLP_TRACES_ENDPOINT', '')
    or os.environ.get('OTEL_EXPORTER_OTLP_ENDPOINT', '')
    or os.environ.get('JAEGER_HOST', '')
    or os.environ.get('ENABLE_CONSOLE_SPAN_EXPORTER', 'false').lower() == 'true'
)
# Escape hatch: set false when a span processor is installed in code rather than through
# any of those variables, so the gate does not disable spans that would have been exported.
TRACING_SPANS_REQUIRE_EXPORTER = os.environ.get('TRACING_SPANS_REQUIRE_EXPORTER', 'true').lower() == 'true'
# The OTel ASGI instrumentation opens a span per ASGI message. Streaming a TTS response
# polls the receive channel per LM token, so that was ~500 empty `http receive` spans per
# request, dwarfing the real ones. Suppressed by default (see _suppress_asgi_message_spans
# in app/main.py); set true to get the upstream behaviour back.
TRACE_ASGI_MESSAGE_SPANS = os.environ.get('TRACE_ASGI_MESSAGE_SPANS', 'false').lower() == 'true'
# How often the LM reader may ask Starlette whether the client is gone. Each check is a
# real ASGI receive (and, when tracing, a span), and aiohttp yields two lines per SSE
# event, so checking per line cost ~2 receives per speech token for no benefit.
DISCONNECT_POLL_S = float(os.environ.get('DISCONNECT_POLL_S', '0.25'))

# Compute device. Empty = auto-detect (cuda -> npu -> cpu). Set to 'npu' to run the
# codec decode on a Huawei Ascend NPU (via torch_npu). On non-cuda devices the CUDA
# graph warmup and CUDA streams are skipped automatically (see app/main.py).
DEVICE = os.environ.get('DEVICE', '')

# Encoder for the reference clip of /v1/audio/vc. Empty = NeuCodec's own encoder. Set it to a Tiny NeuCodec Encoder
# to use a distilled one (app/tiny_encoder.py): it writes NeuCodec's own codes about 2x faster, and w2v-BERT leaves
# GPU memory (VC_ENCODER_FREE_TEACHER). Values: a model name, S4 or S2 (a folder of VC_ENCODER_REPO on Hugging Face),
# org/name[/folder] for another repository, or a local directory / student.pt.
VC_ENCODER = os.environ.get('VC_ENCODER', '')
VC_ENCODER_REPO = os.environ.get('VC_ENCODER_REPO', 'Scicom-intl/Tiny-NeuCodec-Encoder')
VC_ENCODER_BF16 = os.environ.get('VC_ENCODER_BF16', 'true').lower() == 'true'
VC_ENCODER_FREE_TEACHER = os.environ.get('VC_ENCODER_FREE_TEACHER', 'true').lower() == 'true'

# Decoder backbone for every speech-token decode (TTS and VC). Empty = NeuCodec's own. Set it to a folder of
# CODEC_DECODER_REPO (app/tiny_decoder.py): `decoder-finetuned` is NeuCodec's backbone trained further on recordings
# (same size and speed, closer to the recording), `decoder-conv` a 50M conv backbone (3 to 4.5x faster per decode,
# sounds like the released decoder). Both read NeuCodec's own codes, so the LM and the encoder are untouched.
# For the production voice: CODEC_DECODER=<folder> with CODEC_DECODER_REPO=<the private repository that holds it>,
# or the path of that folder. Trained on the LM's own sampled codes against recordings (finetune/decoder/), chosen by
# ear on 2026-12-24 over the released decoder on a page of one-shot decodes. It then served on b300 for 75 minutes and
# was reverted by ear the same day: next to the released decoder on the same tokens the listener still heard fuzz.
# So the released decoder is the only one that has kept a listening verdict in production.
# Trained on the default English voice only: on the Malay and Mandarin voices it is not checked by ear.
CODEC_DECODER = os.environ.get('CODEC_DECODER', '')
CODEC_DECODER_REPO = os.environ.get('CODEC_DECODER_REPO', 'Scicom-intl/Tiny-NeuCodec')

# Dummy streaming-tokens mode: instead of streaming speech tokens from the vLLM LM,
# replay a canned "<|s_N|>..." token string read from this file (e.g. tokens extracted
# from a reference audio). Lets the decode/serving pipeline run without vLLM. Empty = off.
DUMMY_TOKENS_FILE = os.environ.get('DUMMY_TOKENS_FILE', '')
# How many times to replay the canned tokens per request ("keep streaming").
DUMMY_REPEAT = int(os.environ.get('DUMMY_REPEAT', '1'))
# Seconds to sleep between emitted dummy tokens (>0 simulates the LM's token pace).
DUMMY_TOKEN_DELAY = float(os.environ.get('DUMMY_TOKEN_DELAY', '0.0'))

SPEAKERS = [s.strip() for s in SPEAKERS.split(',')]

BUCKET_BATCHES = list(range(1, MAX_BATCH_SIZE + 1, 1))
