# Fine-tuning NeuCodec's decoder for one voice

The released NeuCodec decoder breaks words when it decodes codes of studio speech. This folder trains its backbone
further against recordings, checks the result against the recordings, and writes the folder the server loads.

```
recordings ──prep──▶ codes + 24 kHz audio ──train──▶ checkpoints ──check──▶ pick ──export──▶ CODEC_DECODER=<folder>
                     (released encoder)      (backbone + output layer)   (rules + listening)
```

## The problem (measured 2026-12-23, 736 studio clips of one voice, 125.7 min)

Each clip was encoded and decoded with the released codec, then held against its own recording.

| | released decoder | backbone trained on recordings, same codes |
|---|---|---|
| clips that lose part of a word (15 dB down for 30 ms or more) | 25 of 736 | 0 of 736 |
| longest loss | 140 ms, a whole word | none |
| short shortfalls a minute, low band (8 dB for 6 ms or more) | 34.9 | 6.0 |
| the same, mid band (700 to 3,500 Hz) | 64.6 | 11.4 |

- The codes are fine. The same codes decode cleanly through a backbone that was trained to reproduce recordings.
- Encoding again does not repair it. A 5 ms shift of the audio moves the damage below the 30 ms rule, and a listener
  still hears the word broken.
- So only the decoder changes. The encoder, the codebook, `fc_post_a` and the inverse STFT stay as released, and the
  language model's codes mean what they meant.
- The backbone in the right column was trained on spectral losses alone. It served for five minutes and was rejected
  by ear. This trainer uses discriminators by default for that reason.

## Files

| file | what it does |
|---|---|
| `rules.py` | the two definitions of a broken decode (numpy and scipy only; `tests/test_decoder_rules.py`) |
| `prep.py` | recordings (zip, folder or a json list) to codes and 24 kHz audio, with a dev split by recording |
| `prep_lm.py` | the served language model's own codes for each prepared clip: teacher-forced on the real codes, every frame drawn again with the serving sampler |
| `prep_inputs.py` | for `--encoder`: the 16 kHz audio and w2v-BERT features beside each prepared part |
| `parts.py` | the decoder taken apart: the frozen pieces, the trainable backbone, save and load |
| `data.py` | reads what `prep.py` wrote; crops of one length, so nothing is padded |
| `disc.py` | multi-period and multi-resolution discriminators |
| `train.py` | the training loop (multi-scale log-mel, multi-resolution STFT `st`, texture `tx`, harmonics `hm`, least-squares GAN, feature matching, EMA); `--lm-codes` mixes in the model's codes |
| `check.py` | decodes prepared codes with a decoder and counts dropouts and shortfalls against the recordings; `--robotic` adds a robotic-speech scorer, `--encoder` re-encodes first |
| `decode.py` | decodes language-model takes with a decoder, for listening |
| `export.py` | a checkpoint to `config.json` + `model.safetensors`, read back the way the server reads it |

## Run it

Everything runs from the repository root, in an environment that has the app's requirements (torch, transformers,
librosa, soxr, soundfile, safetensors, scipy). One GPU per process.

```bash
# 1. data: one process per GPU, each takes its share of the files
python -m finetune.decoder.prep --out /data/dec --worker 0 --workers 2 \
    --source studio=/raw/english.zip,/raw/malay.zip --source chunks=/raw/chunks.zip --chunks chunks \
    --source clips=/raw/clips.json

# 2. what the released decoder does on the clips (the bar)
python -m finetune.decoder.check --data /data/dec --sources clips,studio --split dev --decoder released

# 3. train (about 185M parameters; checkpoints every 2,500 steps)
python -m finetune.decoder.train --data /data/dec --out /runs/voice-gan --mix clips=0.2,studio=0.4,chunks=0.4

# 4. score checkpoints on clips the decoder never saw, and on the ones it did
python -m finetune.decoder.check --data /data/dec --sources clips,studio --split dev --decoder /runs/voice-gan/s10000.pt

# 5. listen: the language model's own takes through the new decoder and through the released one
python -m finetune.decoder.decode --tokens takes.jsonl --decoder /runs/voice-gan/s10000.pt --out /listen/new
python -m finetune.decoder.decode --tokens takes.jsonl --decoder released --out /listen/released

# 6. export and serve
python -m finetune.decoder.export /runs/voice-gan/s10000.pt /models/decoder-voice
CODEC_DECODER=/models/decoder-voice uvicorn app.main:app --port 9091
```

## Training on the language model's own codes (2026-12-24; served for 75 minutes, then reverted by ear)

A decoder trained on real codes did not fix what the listener heard on served takes ("still bad, fuzzing", every
decoder). The served model samples its codes, and they are not a recording's codes: on held-out recordings the sampled
code equals the real one in 2.4 % of frames, and a recording with every code swapped for the model's sample decodes
0.84 log-mel from the recording against 0.62 for the real codes.

```bash
# texts.jsonl: {"id": <clip id>, "speaker": ..., "text": ...} for the clips that have a transcript
python -m finetune.decoder.prep_lm --data /data/dec --source studio --texts texts.jsonl --lm /models/served-lm   # 4 samples a clip
python -m finetune.decoder.train --data /data/dec --out /runs/tx --mix studio=1 --lm-codes 0.5 \
    --w ml=15,st=5,tx=20,adv=1,fm=2 --lr 2e-5 --lr-d 2e-4 --d-warmup 2000 --steps 8000 --warmup 500
```

- **`--lm-codes 0.5`**: half of the crops carry the model's sampled codes, the target stays the recording.
- **Mel and STFT losses smooth the spectrum.** From the released decoder the grain (below) fell from 6.9 to 4.8 dB in
  2,000 steps, with or without the GAN: the discriminators sat at chance (loss 0.49) even at ten times the learning
  rate and a 2,000-step head start. The listener called that sound "too smooth", "digital artifact".
- **`tx` (texture loss) keeps it.** It matches how much the log magnitude changes between neighbouring frames and
  neighbouring bins to the recording's, on the active frames. With `tx=20` the grain stays at 6.7 dB.
- **Grain** is printed at every evaluation (`grain`, 5 to 11 kHz; `grain_lo`, 0.3 to 4 kHz): the median change of the
  log magnitude between non-overlapping 512-sample frames. Recordings read 7.0, the released decoder 6.7, a mel-only
  decoder 4.4.

| 42 served takes (21 lines x 2), one decode each | grain 0.3 to 4 kHz | grain 5 to 11 kHz | listener |
|---|---|---|---|
| recordings (for scale) | 7.31 | 7.01 | |
| released decoder | 7.26 | 6.73 | fuzzy |
| trained on recordings, mel only | 6.40 | 4.42 | fuzzy |
| model codes, mel only | 6.32 | 4.43 | too smooth, digital artifact |
| model codes, mel + STFT + texture + GAN, 8,000 steps | 7.57 | 6.68 | chosen on this page, reverted after 75 minutes in production |

Two options were added after the revert. Neither has produced a decoder that beat the released one by ear.

- **`hm` (harmonics loss, `--w ...,hm=N`).** Texture cannot tell clear harmonics from noise between them: both are
  detail. `hm` matches how deep the harmonics stand out in voiced frames, in four bands from 1 to 8 kHz, at the
  recording's own pitch.
- **`--tx-time`** keeps the texture loss over time and drops it over neighbouring bins, which noise also raises.
- Every evaluation prints `harm`: the depth of the harmonics in 4 to 8 kHz, over the recording's. Every decoder
  tuned so far reads below the released one.

On 31 held-out clips with real codes the chosen decoder drops no word (released: 1 clip) and reads 16.5 / 28.8
shortfalls a minute (released 28.6 / 59.3). It is 3.1 hours of one voice: the other voices and Mandarin were checked
by speech recognition only.

## Training the encoder too (`train.py --encoder`)

Asked for on 2026-12-23, after early decoder-only checkpoints still sounded damaged in places. The acoustic branch,
the semantic adapter and the mixing layer train with the decoder, through the quantizer's straight-through gradient.
w2v-BERT, the codebook and `fc_post_a` stay as released.

```bash
python -m finetune.decoder.prep_inputs --data /data/dec --sources clips,studio,chunks     # 16 kHz audio + w2v-BERT features, CPU
python -m finetune.decoder.train --data /data/dec --out /runs/voice-joint --mix clips=0.2,studio=0.4,chunks=0.4 \
    --encoder --frames 1600 --init /runs/voice-gan/s6000.pt
python -m finetune.decoder.check --data /data/dec --sources clips --split dev --decoder /runs/voice-joint/s4000.pt --encoder /runs/voice-joint/s4000.pt
```

- **The codes change, quickly.** A code depends on what surrounds it: the released encoder itself reproduces only 55 %
  of a clip's stored codes when it reads a crop of it, and 100 steps of joint training moved a third of the codes.
  So this is a new tokenizer: every clip a language model trains on is encoded again with the trained encoder, and
  the model is tuned on the new codes. `--stay` pulls the latent toward the released encoder; at 1.0 it barely holds.
- **`check.py --encoder`** encodes every recording again before decoding, which is the round trip the data would get,
  and prints the share of codes that stayed.
- **Memory:** the acoustic branch runs on the waveform. 3,200 frames a step needs over 100 GB; 1,600 needs 60 GB.
- **Not measured yet:** whether it beats decoder-only on clips neither has seen, and what the language model loses
  or gains on the new codes.

## Choosing a checkpoint

In this order. A later line never overrides an earlier one.

1. **A listener.** The decoder that passed every automatic check on 2026-11-28 sounded bad in production. Step 5
   exists so that a person hears the language model's takes before anything serves.
2. **No dropout** on any clip, train and dev (`check.py`, first columns).
3. **Fewer shortfalls** than the released decoder on dev clips (last columns).
4. **No loss on language-model takes.** A decoder retrained on recordings can lose on the model's own codes. Compare
   step 5's two folders.

## Traps

- **Never pad a batch.** The backbone attends over the whole window, so padding changes the audio that is kept.
  `data.py` draws crops of one length per step, and `check.py` decodes one clip at a time.
- **Scores peak before the losses do.** Keep checkpoints and choose by `check.py` and by ear, not by the loss.
- **A recording and its chunks share one split.** Otherwise dev measures audio the decoder has already seen.
- **A lower mel distance can be the smoother decoder.** Read `grain` next to it, and let the listener decide.
- **`kd` teaches the faults.** The loss toward the released decoder's output keeps the pairing with the language
  model, and also keeps the dropouts. It is off by default.
