"""Recordings -> what the decoder trains on: NeuCodec's codes and the 24 kHz audio they were made from.

    python -m finetune.decoder.prep --out /data/dec \
        --source studio=/data/recordings.zip,/data/more.zip --source chunks=/data/chunks.zip --chunks chunks \
        --source clips=/data/clips.json --worker 0 --workers 2

A source is a name and one or more of: a .zip of wav files, a folder of wav files, or a .json list of
{"id": ..., "file": ...}. Codes come from the released encoder exactly as the TTS training data is encoded (the
vendored `app.neucodec`, 16 kHz in, one clip per call: nothing is padded). Written per source and worker:

    <out>/<source>/part-NN.codes   uint16, one per frame (50 a second)
    <out>/<source>/part-NN.wav     int16 at 24 kHz, 480 samples under every frame
    <out>/<source>/part-NN.jsonl   one row per clip: id, group, split, off (frames), n (frames)

Split: `--dev` of the RECORDINGS go to dev (by name), and every chunk of a recording follows it (`--chunks` names the
sources whose files end in -NNN, a chunk index), so dev measures audio the decoder never trained on.
Clips over 30 s are cut into pieces of 20 s or less; clips under 0.6 s are left out.
"""
import argparse
import hashlib
import io
import json
import os
import re
import sys
import zipfile

import numpy as np

MAX_S, PIECE_S, MIN_S = 30.0, 20.0, 0.6


def h01(s):
    return int(hashlib.md5(s.encode()).hexdigest()[:8], 16) / 0xffffffff


def items(paths, chunked):
    """-> (id, recording name, group, load()) for every wav of a source."""
    import soundfile as sf
    seen = set()
    for path in paths:
        if path.endswith('.json'):
            for r in json.load(open(path)):
                yield r['id'], r.get('recording', r['id']), r.get('src', os.path.basename(path)), (lambda p=r['file']: sf.read(p, dtype='float32'))
            continue
        if path.endswith('.zip'):
            zf = zipfile.ZipFile(path)
            members = [(m, (lambda zf=zf, m=m: sf.read(io.BytesIO(zf.read(m)), dtype='float32'))) for m in sorted(zf.namelist())]
        else:
            members = [(os.path.join(d, f), (lambda p=os.path.join(d, f): sf.read(p, dtype='float32'))) for d, _, fs in sorted(os.walk(path)) for f in sorted(fs)]
        group = os.path.splitext(os.path.basename(path.rstrip('/')))[0]
        for m, load in members:
            if not m.lower().endswith('.wav') or '__MACOSX' in m:
                continue
            base = os.path.basename(m)[:-4]
            if (group, base) in seen:                     # the same chunk under another text variant: one copy
                continue
            seen.add((group, base))
            yield f'{group}/{base}', (re.sub(r'-\d{3}$', '', base) if chunked else base), group, load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--source', action='append', required=True, help='name=path[,path...]')
    ap.add_argument('--chunks', default='', help='sources whose files are chunks of a recording (name ends in -NNN)')
    ap.add_argument('--dev', type=float, default=0.03)
    ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--workers', type=int, default=1)
    a = ap.parse_args()
    import soxr
    import torch
    from .parts import load_codec
    codec = load_codec('cuda')
    chunked = set(filter(None, a.chunks.split(',')))
    for spec in a.source:
        name, paths = spec.split('=', 1)
        out = f'{a.out}/{name}'
        os.makedirs(out, exist_ok=True)
        base = f'{out}/part-{a.worker:02d}'
        if os.path.exists(base + '.done'):
            print(name, 'already done')
            continue
        fc, fw, fj = open(base + '.codes', 'wb'), open(base + '.wav', 'wb'), open(base + '.jsonl', 'w')
        off = n = 0
        for uid, rec, group, load in items(paths.split(','), name in chunked):
            if int(h01('w:' + uid) * 1e6) % a.workers != a.worker:
                continue
            try:
                y, sr = load()
            except Exception as e:                        # an unreadable file is skipped, and said
                print('skip', uid, repr(e)[:80], flush=True)
                continue
            y = y.mean(1) if y.ndim > 1 else y
            dur = len(y) / sr
            if dur < MIN_S:
                continue
            k = 1 if dur <= MAX_S else int(np.ceil(dur / PIECE_S))
            edges = np.linspace(0, len(y), k + 1).astype(int)
            split = 'dev' if h01('s:' + rec) < a.dev else 'train'
            for j in range(k):
                w = y[edges[j]:edges[j + 1]]
                y16 = soxr.resample(w, sr, 16000).astype(np.float32)
                with torch.no_grad():
                    codes = codec.encode_code(torch.from_numpy(y16)[None, None]).reshape(-1).cpu().numpy()
                F = len(codes)
                y24 = soxr.resample(w, sr, 24000).astype(np.float32)
                t = np.zeros(F * 480, np.float32)
                t[:min(len(y24), F * 480)] = y24[:F * 480]
                fc.write(codes.astype(np.uint16).tobytes())
                fw.write((np.clip(t, -1, 1) * 32767).astype(np.int16).tobytes())
                fj.write(json.dumps({'id': uid if k == 1 else f'{uid}@{j}', 'group': group, 'split': split, 'off': off, 'n': F, 'rate': sr,
                                     'peak': round(float(np.abs(t).max()), 4)}, ensure_ascii=False) + '\n')
                off += F
                n += 1
                if n % 500 == 0:
                    fj.flush()
                    print(name, a.worker, n, f'{off / 50 / 3600:.2f} h', flush=True)
        for f in (fc, fw, fj):
            f.close()
        open(base + '.done', 'w').write(str(n))
        print('PREP_DONE', name, a.worker, n, f'{off / 50 / 3600:.2f} h', flush=True)


if __name__ == '__main__':
    sys.exit(main())
