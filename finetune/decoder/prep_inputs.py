"""What the ENCODER reads, for training it too (`train.py --encoder`): next to every prepared part, the clip at 16 kHz
and the semantic model's input features, computed on the whole clip as at inference.

    python -m finetune.decoder.prep_inputs --data /data/dec --sources clips,studio,chunks --procs 24

    part-NN.w16   int16 at 16 kHz, 320 samples under every frame
    part-NN.fb    float16 [frames, 160], the w2v-BERT feature extractor's output for the whole clip (its own
                  per-clip normalisation), one row per code frame

CPU only. The 16 kHz audio is resampled from the stored 24 kHz recording.
"""
import argparse
import glob
import json
import multiprocessing as mp
import os

import numpy as np


def init():
    global FE
    os.environ['OMP_NUM_THREADS'] = '1'
    from transformers import AutoFeatureExtractor
    FE = AutoFeatureExtractor.from_pretrained('facebook/w2v-bert-2.0')


def one(a):
    import soxr
    base, off, n = a
    wav = np.memmap(base + '.wav', np.int16, 'r')
    y = soxr.resample(wav[off * 480:(off + n) * 480].astype(np.float32) / 32767, 24000, 16000).astype(np.float32)
    t = np.zeros(n * 320, np.float32)
    t[:min(len(y), n * 320)] = y[:n * 320]
    f = FE(np.pad(t, (0, 320)), sampling_rate=16000, return_tensors='np').input_features[0]       # the codec pads 320 samples too
    fb = np.zeros((n, 160), np.float32)
    fb[:min(n, len(f))] = f[:n]
    return off, n, (np.clip(t, -1, 1) * 32767).astype(np.int16), fb.astype(np.float16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--sources', required=True)
    ap.add_argument('--procs', type=int, default=24)
    a = ap.parse_args()
    with mp.get_context('spawn').Pool(a.procs, init) as pool:
        for src in a.sources.split(','):
            for idx in sorted(glob.glob(f'{a.data}/{src}/part-*.jsonl')):
                base = idx[:-len('.jsonl')]
                if os.path.exists(base + '.fb.done') or not os.path.exists(base + '.done'):
                    continue
                rows = [json.loads(l) for l in open(idx)]
                tot = sum(r['n'] for r in rows)
                w16 = np.lib.format.open_memmap(base + '.w16.npy', mode='w+', dtype=np.int16, shape=(tot * 320,))
                fb = np.lib.format.open_memmap(base + '.fb.npy', mode='w+', dtype=np.float16, shape=(tot, 160))
                for off, n, y, f in pool.imap_unordered(one, [(base, r['off'], r['n']) for r in rows], chunksize=16):
                    w16[off * 320:(off + n) * 320] = y
                    fb[off:off + n] = f
                w16.flush(); fb.flush()
                open(base + '.fb.done', 'w').write(str(len(rows)))
                print('INPUTS_DONE', base, len(rows), flush=True)


if __name__ == '__main__':
    main()
