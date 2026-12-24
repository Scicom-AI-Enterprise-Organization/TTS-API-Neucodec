"""Is a decoder's audio broken? Decode the prepared codes with it and hold each decode against its own recording.

    python -m finetune.decoder.check --data /data/dec --sources clips,studio --split dev --decoder released
    python -m finetune.decoder.check --data /data/dec --sources clips --split train --decoder /runs/voice-gan/s10000.pt --save /tmp/decodes

`--decoder`: `released` (NeuCodec's own), a decoder folder (config.json + model.safetensors) or a training checkpoint.
Per source it prints the two rules of finetune/decoder/rules.py: clips with a dropout (15 dB for 30 ms) and
shortfalls (8 dB for 6 ms, per minute of active band, low and mid), plus the worst clips. `--out` keeps every event.
`--robotic model.onnx` adds a robotic-speech scorer's alarms a minute on the recording and on the decode (needs
onnxruntime; on the same clips the released decoder fires about three times as often as the studio audio).
The released decoder on one voice's studio clips, for scale: dropouts in 3.4 % of clips, 35 low and 65 mid shortfalls
a minute; a backbone trained against the recordings: 0 %, 6 and 11.
"""
import argparse
import json
import multiprocessing as mp
import os

import numpy as np


_robotic = {}


def robotic_alarms(path, y, thr):
    """Alarms of a robotic-speech scorer (an ONNX file: "audio" float32 [1, N] at 16 kHz -> "robotic" [1, frames], one
    score every 10 ms, e.g. Scicom-intl/robotic-contour): runs of frames at or above `thr`."""
    import onnxruntime as ort
    import soxr
    if path not in _robotic:
        o = ort.SessionOptions()
        o.intra_op_num_threads = 1
        _robotic[path] = ort.InferenceSession(path, o, providers=['CPUExecutionProvider'])
    x = soxr.resample(np.asarray(y, np.float32), 24000, 16000).astype(np.float32)
    i = np.flatnonzero(_robotic[path].run(None, {'audio': x[None]})[0][0] >= thr)
    return 0 if not len(i) else 1 + int((np.diff(i) > 3).sum())          # spots within 30 ms are one, as the model's own `spots`


def score(a):
    from .rules import dropouts, shortfalls
    uid, group, ref, dec, rob, thr = a
    d = dropouts(ref, dec)
    s = shortfalls(ref, dec)
    out = {'id': uid, 'group': group, 'sec': round(len(ref) / 24000, 2), **d, **s}
    if rob:
        out['robotic_rec'], out['robotic_dec'] = robotic_alarms(rob, ref, thr), robotic_alarms(rob, dec, thr)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--sources', required=True)
    ap.add_argument('--split', default='dev')
    ap.add_argument('--decoder', default='released')
    ap.add_argument('--limit', type=int, default=0, help='clips per source (0 = all)')
    ap.add_argument('--save', default='', help='folder for the decodes (24 kHz wav), to listen')
    ap.add_argument('--out', default='', help='json with every event')
    ap.add_argument('--encoder', default='', help='a checkpoint of `train.py --encoder`: encode every recording again with it, then decode')
    ap.add_argument('--procs', type=int, default=16)
    ap.add_argument('--robotic', default='', help='optional: a robotic-speech scorer (.onnx); alarms a minute, recording and decode')
    ap.add_argument('--robotic-thr', type=float, default=0.95)
    a = ap.parse_args()
    import soundfile as sf
    import torch
    from .data import AudioCodes
    from .parts import load_codec, load_decoder_into, load_encoder_into
    codec = load_decoder_into(load_codec('cuda'), a.decoder)
    if a.encoder:
        import soxr
        load_encoder_into(codec, a.encoder)
    same = [0, 0]
    data = AudioCodes(a.data, a.sources.split(','), a.split, min_frames=30)
    if a.save:
        os.makedirs(a.save, exist_ok=True)
    res = {}
    with mp.get_context('spawn').Pool(a.procs) as pool:
        for src in data.by_src:
            jobs = []
            for i, (uid, group, codes, ref) in enumerate(data.all(src)):
                if a.limit and i >= a.limit:
                    break
                with torch.no_grad():
                    if a.encoder:                      # the round trip with the trained encoder, as data would be encoded
                        new = codec.encode_code(torch.from_numpy(soxr.resample(ref, 24000, 16000).astype(np.float32))[None, None]).reshape(-1).cpu()
                        k = min(len(new), len(codes))
                        same[0] += int((new[:k] == codes[:k]).sum()); same[1] += k
                        codes, ref = new[:k], ref[:k * 480]
                    dec = codec.decode_code(codes.to('cuda')[None, None])[0, 0].float().cpu().numpy()
                if a.save:
                    sf.write(os.path.join(a.save, uid.replace('/', '__') + '.wav'), dec, 24000, subtype='FLOAT')
                jobs.append((uid, group, ref, dec, a.robotic, a.robotic_thr))
            res[src] = pool.map(score, jobs, chunksize=8)
    print(f'decoder {a.decoder} | split {a.split}' + (f' | encoder {a.encoder}: {100 * same[0] / max(1, same[1]):.1f} % of codes equal to the stored ones' if a.encoder else ''))
    print('source            clips   min | dropout clips  events | added | shortfalls a minute: low   mid | clips with any shortfall')
    for src, rows in res.items():
        n = len(rows)
        lo, mid = sum(len(r['low']) for r in rows), sum(len(r['mid']) for r in rows)
        la, ma = sum(r['low_active_s'] for r in rows), sum(r['mid_active_s'] for r in rows)
        print('%-16s %6d %5.1f |   %4d (%4.1f %%)  %5d | %5d |                     %5.1f %5.1f | %d' % (
            src, n, sum(r['sec'] for r in rows) / 60, sum(bool(r['drop']) for r in rows), 100 * np.mean([bool(r['drop']) for r in rows]) if n else 0,
            sum(len(r['drop']) for r in rows), sum(len(r['add']) for r in rows), 60 * lo / max(la, 1e-9), 60 * mid / max(ma, 1e-9),
            sum(bool(r['low'] or r['mid']) for r in rows)))
        if a.robotic:
            m = sum(r['sec'] for r in rows) / 60
            print('      robotic alarms a minute: recording %.2f, decode %.2f' % (sum(r['robotic_rec'] for r in rows) / m, sum(r['robotic_dec'] for r in rows) / m))
        worst = sorted(((e[1] - e[0], e[2], r['id'], e[0]) for r in rows for e in r['drop']), reverse=True)[:8]
        for w in worst:
            print('      %-60s at %6.2f s  %3.0f ms  %2.0f dB down' % (w[2][-60:], w[3], w[0] * 1000, w[1]))
    if a.out:
        json.dump({'decoder': a.decoder, 'split': a.split, 'sources': res}, open(a.out, 'w'))


if __name__ == '__main__':
    main()
