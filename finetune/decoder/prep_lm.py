"""The codes the language model would write for each recording, frame by frame: what the decoder meets in production.

    python -m finetune.decoder.prep_lm --data /data/dec --source studio --texts texts.jsonl --lm /path/checkpoint

Why: a decoder trained on codes of recordings is clean on recordings and still rough on the language model's takes.
The model does not write the codes a recording has. Shown the real codes so far, its sampled code equals the real one
in about 2 % of frames, and a recording decoded from such codes is 0.84 log-mel away from itself where its real codes
are 0.62 (21 held-out clips, the released decoder). The vocoder remedy for this is old: train on the acoustic
model's teacher-forced output against the recording.

For every clip of `--source` that has a text, the model reads `<|im_start|>{speaker}: {text}<|speech_start|>` and the
clip's real codes (teacher forcing), and each frame's code is drawn again from what the model predicts there, with
production's sampler: repetition penalty over the real codes before the frame, then temperature. Words, timing and
melody stay the recording's, so the 24 kHz audio in `<source>/part-NN.wav` is still the target. Written next to the
real codes, same layout:

    <data>/<source>/part-NN.lm<k>.codes   uint16, one per frame, k = 0 .. --samples - 1
    <data>/<source>/part-NN.lm.done       {"samples", "clips", "with_text", "equal"}  (equal: share of frames that kept the real code)

A clip without a text keeps its real codes in every sample. `texts.jsonl`: one {"id", "speaker", "text"} a line, `id`
as in part-NN.jsonl. Train with `finetune.decoder.train --lm-codes 0.7`.
"""
import argparse
import glob
import json
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--source', action='append', required=True)
    ap.add_argument('--texts', required=True)
    ap.add_argument('--lm', required=True, help='the served checkpoint (a folder transformers can load)')
    ap.add_argument('--samples', type=int, default=4)
    ap.add_argument('--temperature', type=float, default=0.6)
    ap.add_argument('--repetition-penalty', type=float, default=1.15)
    ap.add_argument('--prompt', default='<|im_start|>{speaker}: {text}<|speech_start|>')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.lm)
    lm = AutoModelForCausalLM.from_pretrained(a.lm, dtype=torch.bfloat16).eval().cuda()
    s0 = tok.convert_tokens_to_ids('<|s_0|>')
    n_codes = 65536
    assert tok.convert_tokens_to_ids(f'<|s_{n_codes - 1}|>') == s0 + n_codes - 1, 'speech codes are not one block of the vocabulary'
    texts = {}
    for line in open(a.texts):
        r = json.loads(line)
        texts[r['id']] = r
    torch.manual_seed(a.seed)
    rep, temp = a.repetition_penalty, a.temperature
    for src in a.source:
        for idx in sorted(glob.glob(f'{a.data}/{src}/part-*.jsonl')):
            base = idx[:-len('.jsonl')]
            if not os.path.exists(base + '.done') or os.path.exists(base + '.lm.done'):
                continue
            rows = [json.loads(l) for l in open(idx)]
            tot = sum(r['n'] for r in rows)
            real = np.memmap(base + '.codes', np.uint16, 'r', shape=(tot,))
            out = np.repeat(np.asarray(real)[None], a.samples, 0)             # clips without a text stay as recorded
            with_text = same = frames = 0
            for i, r in enumerate(rows):
                t = texts.get(r['id'])
                if t is None or not r['n']:
                    continue
                c = torch.from_numpy(real[r['off']:r['off'] + r['n']].astype(np.int64)).cuda()
                ids = tok(a.prompt.format(speaker=t['speaker'], text=t['text']), return_tensors='pt').input_ids.cuda()
                if ids.shape[1] + len(c) > lm.config.max_position_embeddings:
                    continue
                with torch.no_grad():
                    lg = lm(input_ids=torch.cat([ids, c[None] + s0], 1)).logits[0, ids.shape[1] - 1:-1, s0:s0 + n_codes].float()
                    first = torch.full((n_codes,), len(c), device='cuda')         # frame where a code first appears
                    first.scatter_reduce_(0, c, torch.arange(len(c), device='cuda'), 'amin')
                    used = first[None, :] < torch.arange(len(c), device='cuda')[:, None]
                    q = (torch.where(used, torch.where(lg > 0, lg / rep, lg * rep), lg) / temp).softmax(-1)
                    g = torch.multinomial(q, a.samples, replacement=True)         # [F, samples]
                out[:, r['off']:r['off'] + r['n']] = g.T.cpu().numpy().astype(np.uint16)
                with_text += 1
                same += int((g == c[:, None]).sum())
                frames += g.numel()
                if with_text % 500 == 0:
                    print(src, os.path.basename(base), with_text, 'of', len(rows), flush=True)
            for k in range(a.samples):
                out[k].tofile(f'{base}.lm{k}.codes')
            json.dump({'samples': a.samples, 'clips': len(rows), 'with_text': with_text, 'equal': round(same / max(frames, 1), 4),
                       'temperature': temp, 'repetition_penalty': rep}, open(base + '.lm.done', 'w'))
            print('PREP_LM_DONE', src, os.path.basename(base), with_text, 'of', len(rows), 'clips with a text; frames equal to the real code:',
                  f'{100 * same / max(frames, 1):.1f}%', flush=True)


if __name__ == '__main__':
    main()
