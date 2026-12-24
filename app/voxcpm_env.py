"""Configuration of the VoxCPM2 backend (app/voxcpm_main.py). What both backends share (the normalizers, tracing,
speaking rate, the build version) is read once, in app/env.py, and taken from there."""
import os
import logging

from app.env import (                                              # noqa: F401  (re-exported to voxcpm_main)
    VERSION, MODEL_NAME, DEFAULT_SPEAKING_RATE, DEFAULT_NORMALIZE_MALAYSIAN, DEFAULT_NORMALIZER_MODE,
    OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_MODEL_NAME, OPENAI_TIMEOUT, LLM_NORMALIZER_SKIP_PLAIN,
    LLM_NORMALIZER_RULE_FIRST, SENTRY_DSN, FADE_IN_MS, TRACE_ASGI_MESSAGE_SPANS,
)

# --- the model: VoxCPM2 on the nanovllm-voxcpm engine (app/engine.py) ----------------------
# VOXCPM_MODEL: a local model directory (config.json + *.safetensors + audiovae.pth) or a Hugging Face repo id.
#   A full fine-tune checkpoint directory of VoxCPM's trainer is such a directory.
# VOXCPM_DEVICES: GPU indices, comma separated. One engine process per GPU; requests go to the least loaded.
# VOXCPM_MAX_NUM_SEQS: sequences generating at once per GPU (continuous batching: a request joins the running
#   batch at the next step, it does not wait for the batch to finish). More wait in the engine's queue.
# VOXCPM_MAX_BATCHED_TOKENS: prompt tokens admitted per prefill step.
# VOXCPM_GPU_MEMORY_UTILIZATION: share of the card the engine may fill with its KV cache. On a card shared with
#   another process it must cover that process too (the engine sizes from what is free).
# VOXCPM_INFERENCE_TIMESTEPS: diffusion steps per audio patch (the model's default is 10).
# VOXCPM_ENFORCE_EAGER: true = no CUDA graphs (slower, for debugging).
VOXCPM_MODEL = os.environ.get('VOXCPM_MODEL', 'openbmb/VoxCPM2')
VOXCPM_DEVICES = [int(d) for d in os.environ.get('VOXCPM_DEVICES', '0').replace(',', ' ').split()]
VOXCPM_MAX_NUM_SEQS = int(os.environ.get('VOXCPM_MAX_NUM_SEQS', '64'))
VOXCPM_MAX_BATCHED_TOKENS = int(os.environ.get('VOXCPM_MAX_BATCHED_TOKENS', '8192'))
VOXCPM_MAX_MODEL_LEN = int(os.environ.get('VOXCPM_MAX_MODEL_LEN', '4096'))
VOXCPM_GPU_MEMORY_UTILIZATION = float(os.environ.get('VOXCPM_GPU_MEMORY_UTILIZATION', '0.9'))
VOXCPM_INFERENCE_TIMESTEPS = int(os.environ.get('VOXCPM_INFERENCE_TIMESTEPS', '10'))
VOXCPM_ENFORCE_EAGER = os.environ.get('VOXCPM_ENFORCE_EAGER', 'false').lower() == 'true'
# LoRA slots: how many LoRAs can be resident at once and the largest rank among them. 0 slots = LoRA off (a base
# or fully fine-tuned model) unless VOICES_FILE names LoRAs, which are then given a slot each.
VOXCPM_MAX_LORAS = int(os.environ.get('VOXCPM_MAX_LORAS', '0'))
VOXCPM_MAX_LORA_RANK = int(os.environ.get('VOXCPM_MAX_LORA_RANK', '32'))

# --- voices (app/voices.py) -----------------------------------------------------------------
# VOICES_FILE: JSON, {"<voice>": {"lora": "<checkpoint dir>", "prompt_wav": "...", "prompt_text": "...",
#   "ref_wav": "..."}}, every key optional. A voice with nothing is the model speaking as it does unprompted (what a
#   fine-tuned model is). Relative paths are resolved from the file's folder. Empty = the voices in SPEAKERS, plain.
VOICES_FILE = os.environ.get('VOICES_FILE', '')
DEFAULT_SPEAKER = os.environ.get('DEFAULT_SPEAKER', 'husein')
SPEAKERS = [s.strip() for s in os.environ.get('SPEAKERS', DEFAULT_SPEAKER).split(',') if s.strip()]
# A request for a voice that is not configured: 'default' = speak as DEFAULT_SPEAKER, 'error' = 400.
UNKNOWN_VOICE = os.environ.get('UNKNOWN_VOICE', 'default').strip().lower()

# --- request defaults -----------------------------------------------------------------------
# These two share a request field with the LM + NeuCodec backend but not its meaning, so they have their own names.
# Sampling temperature of the engine (VoxCPM's own default is 1.0; the other backend's 0.6 is an LM temperature).
# A client that sends `temperature` gets what it sends.
VOXCPM_TEMPERATURE = float(os.environ.get('VOXCPM_TEMPERATURE', '1.0'))
# `max_tokens`: upper bound on generated audio patches (one patch = 0.16 s of audio), so 2000 = 320 s.
VOXCPM_MAX_TOKENS = int(os.environ.get('VOXCPM_MAX_TOKENS', '2000'))
# Classifier-free guidance of the diffusion decoder (the model's default is 2.0). Requests may send `cfg_value`.
VOXCPM_CFG_VALUE = float(os.environ.get('VOXCPM_CFG_VALUE', '2.0'))

# --- output ---------------------------------------------------------------------------------
# VoxCPM2 writes 48 kHz. The API has always answered 24 kHz PCM16 mono and clients assume it (the OpenAI pcm
# format; the LiveKit openai plugin does not read the X-Audio-Sample-Rate header), so the default stays 24000:
# the stream is halved with a stateful low-pass decimator (app/resample.py). 48000 = as generated.
OUTPUT_SAMPLE_RATE = int(os.environ.get('OUTPUT_SAMPLE_RATE', '24000'))
if OUTPUT_SAMPLE_RATE not in (24000, 48000):
    raise ValueError(f'OUTPUT_SAMPLE_RATE must be 24000 or 48000, got {OUTPUT_SAMPLE_RATE}')
