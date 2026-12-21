"""Teacher-forced parity of app/lm_native's model against vLLM, per position.

Greedy speech-token sequences of two bf16 engines part early: the speech-token distribution is flat (65k codes), so
the top two candidates are often within bf16 rounding of each other. This compares the model itself instead: both
score the SAME sequences (a prompt plus vLLM's greedy speech tokens), vLLM through `prompt_logprobs` (raw logits, no
penalty, no temperature), native through one eager forward over the whole sequence, and HF transformers (bf16,
sdpa: the reference implementation) the same way as a yardstick for what two correct bf16 engines differ by. Per generated position:
|delta logprob| of the token, whether the top-1 token agrees, and at disagreements the top-1/top-2 gap vLLM saw.

    python bench/native_lm_logprobs.py --vllm http://127.0.0.1:9093
"""
import argparse
import asyncio
import json
import os
import statistics as st
import sys

import aiohttp
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench.native_lm_check import SENTENCES, TOKEN_RE, history, plain, vllm_stream  # noqa: E402


@torch.inference_mode()
def native_logprobs(eng, ids):
    """log-softmax of the raw logits at every position of `ids` (row i predicts ids[i + 1])."""
    ps, T = eng.page_size, len(ids)
    pages = list(eng.free_pages)[:(T + ps - 1) // ps]  # the engine is idle: borrow pages, give nothing back
    t = lambda x, dt=torch.int32: torch.tensor(x, dtype=dt, device=eng.device)  # noqa: E731
    eng.prefill_w.plan(t([0, T]).cpu(), t([0, len(pages)]).cpu(), t(pages).cpu(), t([T - (len(pages) - 1) * ps]).cpu(),
                       eng.m.hq, eng.m.hkv, eng.m.d, ps, causal=True, q_data_type=torch.bfloat16,
                       kv_data_type=torch.bfloat16)
    pos = t(list(range(T)))
    slots = t([pages[p // ps] * ps + p % ps for p in range(T)], torch.int64)
    logits = eng.m.forward(t(ids), pos, slots, t(list(range(T)), torch.int64),
                           lambda q, kc, vc: eng.prefill_w.run(q, (kc, vc)))
    return logits.float().log_softmax(-1)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vllm', default='http://127.0.0.1:9093')
    ap.add_argument('--max-tokens', type=int, default=1000)
    args = ap.parse_args()
    from app import lm_native
    eng = await lm_native.get_engine()
    from transformers import AutoModelForCausalLM
    from app.lm_native import resolve
    from app.env import LM_MODEL, LM_REVISION
    hf = AutoModelForCausalLM.from_pretrained(resolve(LM_MODEL, LM_REVISION), dtype=torch.bfloat16,
                                              attn_implementation='sdpa').to(eng.device).eval()
    hdl, hagree = [], 0
    # fresh connections: the scoring below blocks the loop for longer than vLLM's 5 s keep-alive
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600),
                                     connector=aiohttp.TCPConnector(force_close=True)) as session:
        prompts = [plain(v, t) for v, t in SENTENCES]
        base = [await vllm_stream(session, args.vllm, p, args.max_tokens, 0.0, 1.15) for p in prompts]
        for i in range(1, len(SENTENCES)):
            prompts.append(history(SENTENCES[i][0], SENTENCES[i - 1][1], base[i - 1][0]) + plain(*SENTENCES[i]))
        dl, agree, n, gaps_at_flip, gaps_all = [], 0, 0, [], []
        for p in prompts:
            gen, _, _, _ = await vllm_stream(session, args.vllm, p, args.max_tokens, 0.0, 1.15)
            full = p + ''.join(f'<|s_{i}|>' for i in gen)
            body = {'model': 'TTS-model', 'prompt': full, 'max_tokens': 1, 'temperature': 0, 'prompt_logprobs': 2}
            async with session.post(args.vllm + '/v1/completions', json=body) as r:
                j = await r.json()
            plp = j['choices'][0]['prompt_logprobs']
            ids = eng.tok(full).input_ids
            assert len(ids) == len(plp), (len(ids), len(plp))
            lp = native_logprobs(eng, ids)
            with torch.inference_mode():
                hlp = hf(torch.tensor([ids], device=eng.device)).logits[0].float().log_softmax(-1)
            start = len(ids) - len(gen)
            for pos in range(start, len(ids)):
                v = {int(k): x['logprob'] for k, x in plp[pos].items()}
                tok = ids[pos]
                vtop = sorted(v.items(), key=lambda kv: -kv[1])
                ours = lp[pos - 1]
                dl.append(abs(ours[tok].item() - v[tok]))
                hdl.append(abs(hlp[pos - 1][tok].item() - v[tok]))
                hagree += int(hlp[pos - 1].argmax()) == vtop[0][0]
                n += 1
                gap = vtop[0][1] - vtop[1][1] if len(vtop) > 1 else float('inf')
                gaps_all.append(gap)
                if int(ours.argmax()) == vtop[0][0]:
                    agree += 1
                else:
                    gaps_at_flip.append(gap)
    q = lambda xs, f: sorted(xs)[min(len(xs) - 1, int(f * len(xs)))]  # noqa: E731
    print(json.dumps({
        'test': 'teacher-forced logprobs vs vLLM', 'sequences': len(prompts), 'positions': n,
        'abs_dlogprob_mean': round(st.mean(dl), 4), 'abs_dlogprob_p99': round(q(dl, 0.99), 4),
        'abs_dlogprob_max': round(max(dl), 4),
        'top1_agree': round(agree / n, 4),
        'reference_hf_transformers_vs_vllm': {'abs_dlogprob_mean': round(st.mean(hdl), 4),
                                              'abs_dlogprob_p99': round(q(hdl, 0.99), 4),
                                              'abs_dlogprob_max': round(max(hdl), 4),
                                              'top1_agree': round(hagree / n, 4)},
        'vllm_top1_top2_gap_median_all': round(st.median(gaps_all), 3),
        'share_of_positions_with_gap_below_0.05': round(sum(g < 0.05 for g in gaps_all) / n, 3),
        'gap_at_disagreements_median': round(st.median(gaps_at_flip), 4) if gaps_at_flip else None,
        'gap_at_disagreements_max': round(max(gaps_at_flip), 4) if gaps_at_flip else None}))


if __name__ == '__main__':
    asyncio.run(main())
