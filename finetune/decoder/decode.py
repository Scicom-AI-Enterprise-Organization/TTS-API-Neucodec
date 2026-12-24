"""Decode language-model takes with a decoder, to listen to what production would sound like with it.

    python -m finetune.decoder.decode --tokens takes.jsonl --decoder /runs/voice-gan/s10000.pt --out /tmp/takes-new

`takes.jsonl`: one take a line, {"id": ..., "tokens": [speech token ids]} (what `response_format: "tokens"` of
/v1/audio/speech returns). One decode of the whole take, no loudness gain, 24 kHz 16-bit wav per take. A decoder
retrained on recordings can lose on the language model's own codes while it gains on real ones, so these files are
what a listener has to hear before a decoder serves.
"""
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tokens', required=True)
    ap.add_argument('--decoder', default='released')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    import numpy as np
    import soundfile as sf
    import torch
    from .parts import load_codec, load_decoder_into
    codec = load_decoder_into(load_codec('cuda'), a.decoder)
    os.makedirs(a.out, exist_ok=True)
    n = over = 0
    for line in open(a.tokens):
        r = json.loads(line)
        with torch.no_grad():
            y = codec.decode_code(torch.tensor(r['tokens'], device='cuda')[None, None])[0, 0].float().cpu().numpy()
        over += float(np.abs(y).max()) > 1.0
        sf.write(os.path.join(a.out, r['id'] + '.wav'), np.clip(y, -1, 1), 24000, subtype='PCM_16')
        n += 1
    print('DECODED', n, 'takes with', a.decoder, '->', a.out, '| takes peaking above full scale:', int(over))


if __name__ == '__main__':
    main()
