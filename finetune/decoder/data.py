"""Codes with the 24 kHz recording they were made from (written by finetune.decoder.prep)."""
import glob
import json
import os

import numpy as np
import torch


class AudioCodes:
    def __init__(self, root, sources, split, min_frames=50, inputs=False, lm=False):
        """`inputs`: also read the encoder's inputs (prep_inputs.py): 16 kHz audio and w2v-BERT features.
        `lm`: also read the language model's codes for the same audio (prep_lm.py); parts without them are left out."""
        self.by_src, self.inputs, self.lm = {}, inputs, lm
        for src in sources:
            items = []
            for idx in sorted(glob.glob(f'{root}/{src}/part-*.jsonl')):
                base = idx[:-len('.jsonl')]
                if not os.path.exists(base + '.done'):
                    continue
                rows = [json.loads(l) for l in open(idx)]
                tot = sum(r['n'] for r in rows)
                if not tot:
                    continue
                codes = np.memmap(base + '.codes', np.uint16, 'r', shape=(tot,))
                wav = np.memmap(base + '.wav', np.int16, 'r', shape=(tot * 480,))
                extra = (np.load(base + '.w16.npy', mmap_mode='r'), np.load(base + '.fb.npy', mmap_mode='r')) if inputs else None
                if lm:
                    if not os.path.exists(base + '.lm.done'):
                        continue
                    k = json.load(open(base + '.lm.done'))['samples']
                    extra = [np.memmap(f'{base}.lm{j}.codes', np.uint16, 'r', shape=(tot,)) for j in range(k)]
                items += [(codes, wav, r['off'], r['n'], r['id'], r.get('group', src), extra) for r in rows if r['split'] == split and r['n'] >= min_frames]
            if items:
                self.by_src[src] = items
        self.hours = {s: round(sum(i[3] for i in v) / 50 / 3600, 2) for s, v in self.by_src.items()}

    def all(self, src):
        """Every clip of a source, whole: (id, group, codes [F] int64, audio [F * 480] float32)."""
        for codes, wav, off, n, uid, group, _ in self.by_src.get(src, []):
            yield uid, group, torch.from_numpy(codes[off:off + n].astype(np.int64)), wav[off * 480:(off + n) * 480].astype(np.float32) / 32767

    def all_lm(self, src, k=0):
        """As `all`, with sample `k` of the language model's codes in place of the real ones."""
        for codes, wav, off, n, uid, group, alts in self.by_src.get(src, []):
            yield uid, group, torch.from_numpy(alts[k][off:off + n].astype(np.int64)), wav[off * 480:(off + n) * 480].astype(np.float32) / 32767

    def batch(self, rng, frames, size, mix=None, lm=0.0):
        """`size` crops of exactly `frames` codes and their audio (one length, so nothing is padded).
        `mix`: the share of each source in a batch (default: by clip count).
        `lm`: the share of crops that carry the language model's codes instead of the real ones (needs `lm=True`)."""
        srcs = list(self.by_src)
        w = [mix.get(s, 0.0) if mix else len(self.by_src[s]) for s in srcs]
        cs, ys, y16, fb, tries = [], [], [], [], 0
        while len(cs) < size:
            codes, wav, off, n, _, _, extra = rng.choice(self.by_src[rng.choices(srcs, w)[0]])
            if n < frames:
                tries += 1
                assert tries < 1_000_000, f'no clip of {frames} frames in {srcs}'
                continue
            s = off + rng.randrange(n - frames + 1)
            if self.lm and rng.random() < lm:
                codes = rng.choice(extra)
            cs.append(torch.from_numpy(codes[s:s + frames].astype(np.int64)))
            ys.append(torch.from_numpy(wav[s * 480:(s + frames) * 480].astype(np.float32) / 32767))
            if self.inputs:
                y16.append(torch.from_numpy(extra[0][s * 320:(s + frames) * 320].astype(np.float32) / 32767))
                fb.append(torch.from_numpy(extra[1][s:s + frames].astype(np.float32)))
        if self.inputs:
            return torch.stack(cs), torch.stack(ys), torch.stack(y16), torch.stack(fb)
        return torch.stack(cs), torch.stack(ys)
