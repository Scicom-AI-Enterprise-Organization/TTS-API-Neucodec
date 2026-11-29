# Reports

Every number in the README comes from one of these. Each is self-contained. The figures
below follow the same order.

| # | report | one line |
|---|---|---|
| | [INVESTIGATION.md](bench/INVESTIGATION.md) | **Start here.** A demo complaint → six measurements → three fixes, in diagrams |
| 1 | [TTFB.md](bench/TTFB.md) | TTFB, end-to-end, RTF percentiles. The TP=1/2/4 sweep |
| 2 | [PLAYBACK_SPEED.md](bench/PLAYBACK_SPEED.md) | `playback_speed` 0.1→2.0. **0.4** at low concurrency: 32% faster TTFB, no measurable cost |
| 3 | [LIVEKIT.md](bench/LIVEKIT.md) | Through a real agent: +130 ms flat, 0 errors to 16 rooms, and two rig traps |
| 4 | [PADDING_BUG.md](bench/PADDING_BUG.md) | The batcher padded windows and corrupted audio. Fixed. Graphs vs eager by load |
| 4 | [FADE_IN.md](bench/FADE_IN.md) | ~1 response in 20 started mid-waveform with a click. 10 ms fade-in: clicks 3.3–3.8% → 0.0% |
| 5 | [MEGAKERNEL.md](bench/MEGAKERNEL.md) | Precision/int8 do nothing; `torch.compile` fusion up to 2.27×, not enabled |
| 5 | [Tiny-NeuCodec-Encoder](https://huggingface.co/Scicom-intl/Tiny-NeuCodec-Encoder) | Distilled encoder for the voice-cloning reference clip: NeuCodec's own codes, 2.2× faster, w2v-BERT out of GPU memory. `VC_ENCODER=S4` |
| 6 | [PITCH_TONE_AB.md](bench/PITCH_TONE_AB.md) | "Loud and excited mid-sentence": which half is chunking, which is the model |
| 6 | [INTERLEAVE_AB.md](bench/INTERLEAVE_AB.md) | `interleave_id` cuts the chunk-join jump ~25% |
| 7 | [NORMALIZER.md](bench/NORMALIZER.md) | Rule vs LLM text normalization, 497 sentences |
| 8 | [WIDECODEC_AB.md](bench/WIDECODEC_AB.md) | NeuCodec vs WideCodec. Verdict: keep NeuCodec |

Older / reference:

| report | one line |
|---|---|
| [OPTIMIZATION.md](bench/OPTIMIZATION.md) | H100-era throughput work: CUDA graphs, MPS, multi-worker |
| [WEDGE_TEST.md](bench/WEDGE_TEST.md) | Wedge/disconnect handling under a stalled client |
| [bench/livekit/](bench/livekit/) | LiveKit agent stress rig: setup and gotchas |
| [bench/interleave_ab/](bench/interleave_ab/) | The interleave A/B harness (corpus, generate, score) |
| [bench/widecodec_ab/](bench/widecodec_ab/) | Codec A/B harness: one token stream, two decoders |
| [bench/multilingual_normalizer/](bench/multilingual_normalizer/) | 16-locale written→spoken dataset generator |
| [bench/synth/](bench/synth/) | Render a sentence file through N checkpoints |

## 1. Latency

<p>
<img src="docs/img/latency_ttfb.png" alt="time to first audio byte" width="49%">
<img src="docs/img/latency_e2e.png" alt="end-to-end time" width="49%">
<img src="docs/img/latency_rtf.png" alt="real-time factor" width="49%">
</p>

TTFB p50 **102 ms** single-stream, **195 ms** at concurrency 32. RTF p50 0.096 → 0.152.
Details: [TTFB.md](bench/TTFB.md).

## 2. First decode window

<p>
<img src="docs/img/playback_ttfb.png" alt="TTFB" width="49%">
<img src="docs/img/playback_loudness.png" alt="loudness" width="49%">
<img src="docs/img/playback_seams.png" alt="seams over 3 dB" width="49%">
</p>

`0.4` gives TTFB 70 ms against 0.75's 103 ms, with loudness, pitch and MOS unchanged within noise.
⚠ Client buffer falls to **30 ms at concurrency 32** (0.75 keeps 390 ms) while the TTFB win shrinks
to 11%. Use 0.4 at low concurrency. Keep 0.75 near 32.
Details: [PLAYBACK_SPEED.md](bench/PLAYBACK_SPEED.md).

## 3. Through a LiveKit agent

<p>
<img src="docs/img/livekit_ttfb.png" alt="LiveKit TTFB" width="49%">
<img src="docs/img/livekit_loudness.png" alt="LiveKit loudness" width="49%">
<img src="docs/img/livekit_tail.png" alt="LiveKit TTFB per utterance" width="49%">
</p>

TTFB is flat from 1 to 16 rooms (0.232 → 0.258 s). The agent + WebRTC tax is a constant
**+111 to +136 ms**, not a slope, so a LiveKit TTFB regression is almost never LiveKit.
0 errors in 688 utterances. Loudness sd stays 0.92–1.26 dB. `interleave_id` costs ~64 ms
and shrinks under load. Full report: [LIVEKIT.md](bench/LIVEKIT.md).

<p>
<img src="docs/img/livekit_client_ttfb.png" alt="one client process against two" width="49%">
<img src="docs/img/livekit_client_cpu.png" alt="who was busy" width="49%">
</p>

The first 16-room run reported an 8.4 s TTFB cliff. It was the load client: one python
process cannot drive more than ~8 rooms, and its own scheduling delay is charged to the
server. Split over two processes, the same 16 rooms returned **0.307 s**.

## 4. Saturation and decode correctness

<p>
<img src="docs/img/saturation_throughput.png" alt="throughput" width="49%">
<img src="docs/img/saturation_codec.png" alt="codec GPU" width="49%">
<img src="docs/img/saturation_buffer.png" alt="client buffer" width="49%">
</p>

The codec GPU is the only resource that climbs with load. It reaches 96% at 6% memory
bandwidth. Launch-bound, not bandwidth-bound.

<p>
<img src="docs/img/padding_bug.png" alt="padding bug" width="60%">
</p>

The batcher padded windows with token id 0. A non-causal decoder mixes that into the audio
it keeps. Fixed 2026-09-22. Details: [PADDING_BUG.md](bench/PADDING_BUG.md).

<p>
<img src="docs/img/cuda_graphs.png" alt="cuda graphs" width="60%">
</p>

With the fix, graphs are bit-exact and worth 1.0× at c=8, 1.44× at c=32, 1.54× at c=64.

<p>
<img src="docs/img/fade_in_clicks.png" alt="clicks" width="49%">
<img src="docs/img/fade_in_first_ms.png" alt="first millisecond" width="49%">
<img src="docs/img/fade_in_example.png" alt="one voiced start" width="49%">
</p>

About 1 response in 20 opened at full level on its first sample, a click, because the LM
started voiced. A 10 ms fade-in (`FADE_IN_MS`) takes clicks from 3.3–3.8% to 0.0% at every
load. That treats the symptom. The voiced start is the model. Details: [FADE_IN.md](bench/FADE_IN.md).

## 5. Making the codec faster

<p>
<img src="docs/img/precision_matrix.png" alt="precision matrix" width="60%">
</p>

fp16 cannot run: cuFFT rejects the ISTFT dims in half precision. bf16, TF32 and int8 do not
beat fp32. The decoder is launch-bound (609 kernels per decode), not arithmetic-bound.

<p>
<img src="docs/img/megakernel_speedup.png" alt="compile speedup" width="49%">
<img src="docs/img/megakernel_compile.png" alt="compile cost" width="49%">
</p>

Fusion is the only lever that works, up to 2.27× per decode. A ~10 s compile per new window
length blocks it, so it is off. Details: [MEGAKERNEL.md](bench/MEGAKERNEL.md).

## 6. Pitch, tone and chunk joins

<p>
<img src="docs/img/pitch_tone.png" alt="pitch and tone" width="49%">
<img src="docs/img/interleave_ab.png" alt="interleave A/B" width="49%">
</p>

Half of the audible tone jumps come from chunking, half from the model. `interleave_id` cuts
the chunk-join jump ~25%. Details: [PITCH_TONE_AB.md](bench/PITCH_TONE_AB.md), [INTERLEAVE_AB.md](bench/INTERLEAVE_AB.md).

## 7. Text normalization

<p>
<img src="docs/img/normalizer.png" alt="normalizer agreement" width="60%">
</p>

Details: [NORMALIZER.md](bench/NORMALIZER.md).

## 8. Codec choice

<p>
<img src="docs/img/widecodec_ab.png" alt="widecodec A/B" width="60%">
</p>

Details: [WIDECODEC_AB.md](bench/WIDECODEC_AB.md).

All figures: `bench/plots/make_figures.py`.
