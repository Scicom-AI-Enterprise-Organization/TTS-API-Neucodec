"""Check app/lm_native (LM_BACKEND=native) against a vLLM server of the same checkpoint, LM only (no codec).

  parity  greedy (temperature 0) speech tokens from both, same prompts (plain and interleaved, 3 languages):
          identical sequences, where the first token differs, length ratio. bf16 kernels differ in the last bit,
          so a long greedy sequence can flip at a near-tie and then diverge; identical prefixes for most of the
          length is the expectation.
  sampled temperature 0.6 / repetition penalty 1.15 (production's): length distribution of both.
  speed   streams at concurrency 1..N, `--tokens` speech tokens each: time to first token and per-stream time per
          output token, aggregate tokens/s. Native in this process; vLLM over its HTTP streaming API, the way
          tts-api reads it.

    python bench/native_lm_check.py --model <dir or repo> [--revision R] --vllm http://127.0.0.1:9093 parity speed
"""
import argparse
import asyncio
import json
import os
import random
import re
import statistics as st
import sys
import time

import aiohttp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TOKEN_RE = re.compile(r'<\|s_(\d+)\|>')
SENTENCES = [
    ('TM_English_Normal', 'Thank you for calling, how can I help you today?'),
    ('TM_English_Normal', 'Your bill for this month is one hundred and twenty ringgit fifty sen.'),
    ('TM_English_Normal', 'Could you please confirm your full name and the last four digits of your account number?'),
    ('TM_English', 'I have updated your address to twenty one Jalan Uptown, Kuala Lumpur.'),
    ('TM_English', 'The technician will arrive between nine in the morning and one in the afternoon.'),
    ('TM_Malay', 'Terima kasih kerana menghubungi kami, ada apa yang boleh saya bantu?'),
    ('TM_Malay', 'Bil anda untuk bulan ini ialah seratus dua puluh ringgit lima puluh sen.'),
    ('TM_Malay', 'Boleh saya tahu nama penuh dan nombor kad pengenalan anda?'),
    ('TM_Malay', 'Pasukan teknikal kami akan menghubungi anda dalam masa dua puluh empat jam.'),
    ('TM_Mandarin', '感谢您的来电，请问有什么可以帮您？'),
    ('TM_Mandarin', '您本月的账单是一百二十令吉五十仙。'),
    ('TM_Mandarin', '我们的技术人员会在明天上午九点到下午一点之间到达。'),
    ('husein', 'Okay, sekejap ya, saya semak dulu akaun encik.'),
    ('idayu', 'Baik, permohonan anda telah berjaya dihantar.'),
    ('TM_English_Normal', 'Is there anything else I can help you with?'),
    ('TM_Malay', 'Adakah terdapat perkara lain yang boleh saya bantu?'),
]


def plain(voice, text):
    return f'<|im_start|>{voice}: {text}<|speech_start|>'


def history(voice, text, ids):
    return f'<|im_start|>{voice}: {text}<|speech_start|>' + ''.join(f'<|s_{i}|>' for i in ids) + '<|im_end|>'


async def vllm_stream(session, url, prompt, max_tokens, temperature, rep):
    body = {'model': 'TTS-model', 'prompt': prompt, 'max_tokens': max_tokens, 'temperature': temperature,
            'repetition_penalty': rep, 'stream': True}
    t0 = time.perf_counter()
    times, text, fr = [], [], None
    async with session.post(url + '/v1/completions', json=body) as r:
        assert r.status == 200, await r.text()
        async for line in r.content:
            if not line.startswith(b'data: ') or line.strip() == b'data: [DONE]':
                continue
            c = json.loads(line[6:])['choices'][0]
            if c.get('text'):
                n = len(TOKEN_RE.findall(c['text']))
                times += [time.perf_counter()] * n
                text.append(c['text'])
            fr = c.get('finish_reason') or fr
    return [int(x) for x in TOKEN_RE.findall(''.join(text))], fr, t0, times


async def native_stream(prompt, max_tokens, temperature, rep):
    from app import lm_native
    t0 = time.perf_counter()
    times, text, fr = [], [], None
    async for d, f in lm_native.stream(prompt, {'max_tokens': max_tokens, 'temperature': temperature,
                                                'repetition_penalty': rep}):
        n = len(TOKEN_RE.findall(d))
        times += [time.perf_counter()] * n
        text.append(d)
        fr = f or fr
    return [int(x) for x in TOKEN_RE.findall(''.join(text))], fr, t0, times


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else None


async def parity(args, session):
    prompts = [plain(v, t) for v, t in SENTENCES]
    # interleaved: the previous sentence (same voice family) and its tokens as history, as a reply's next chunk
    base = await asyncio.gather(*[vllm_stream(session, args.vllm, p, args.max_tokens, 0.0, 1.15) for p in prompts])
    for i in range(1, len(SENTENCES)):
        (v0, t0), (v1, t1) = SENTENCES[i - 1], SENTENCES[i]
        prompts.append(history(v1, t0, base[i - 1][0]) + plain(v1, t1))
    rows = []
    for p in prompts:
        a, fa, _, _ = await vllm_stream(session, args.vllm, p, args.max_tokens, 0.0, 1.15)
        b, fb, _, _ = await native_stream(p, args.max_tokens, 0.0, 1.15)
        rows.append((len(a), len(b), first_diff(a, b), fa, fb))
    same = sum(1 for r in rows if r[2] is None)
    div = [r[2] / max(1, min(r[0], r[1])) for r in rows if r[2] is not None]
    print(json.dumps({'test': 'greedy parity', 'prompts': len(rows), 'identical': same,
                      'diverged_at_fraction_of_length': [round(x, 2) for x in div],
                      'len_vllm_mean': round(st.mean(r[0] for r in rows), 1),
                      'len_native_mean': round(st.mean(r[1] for r in rows), 1),
                      'finish_same': sum(1 for r in rows if r[3] == r[4]),
                      'rows': [r[:3] for r in rows]}))
    # sampled, production settings: lengths per prompt (seconds of speech = tokens / 50)
    la, lb = [], []
    for p in prompts[:len(SENTENCES)]:
        for _ in range(args.samples):
            la.append(len((await vllm_stream(session, args.vllm, p, args.max_tokens, 0.6, 1.15))[0]))
            lb.append(len((await native_stream(p, args.max_tokens, 0.6, 1.15))[0]))
    print(json.dumps({'test': 'sampled lengths (T 0.6, rep 1.15)', 'n': len(la),
                      'vllm_mean': round(st.mean(la), 1), 'native_mean': round(st.mean(lb), 1),
                      'vllm_sd': round(st.pstdev(la), 1), 'native_sd': round(st.pstdev(lb), 1),
                      'hit_max_vllm': sum(x >= args.max_tokens for x in la),
                      'hit_max_native': sum(x >= args.max_tokens for x in lb)}))


async def speed(args, session):
    rng = random.Random(0)
    for which in args.engines:
        for c in args.concurrency:
            async def one(i):
                v, t = SENTENCES[rng.randrange(len(SENTENCES))]
                p = plain(v, t)
                if which == 'vllm':
                    ids, _, t0, times = await vllm_stream(session, args.vllm, p, args.tokens, 0.6, 1.0)
                else:
                    ids, _, t0, times = await native_stream(p, args.tokens, 0.6, 1.0)
                ttft = times[0] - t0 if times else float('nan')
                tpot = (times[-1] - times[0]) / (len(times) - 1) if len(times) > 1 else float('nan')
                return ttft, tpot, len(ids)
            # 1.0 repetition penalty so every stream runs the full --tokens (EOS still possible; counted as is).
            # Closed loop: c workers, each running --rounds streams back to back, so c streams are in flight.
            async def worker(i):
                return [await one(i) for _ in range(args.rounds)]
            await asyncio.gather(*[one(i) for i in range(min(c, 4))])      # warm
            t = time.perf_counter()
            res = [r for rs in await asyncio.gather(*[worker(i) for i in range(c)]) for r in rs]
            wall = time.perf_counter() - t
            print(json.dumps({'test': 'speed', 'engine': which, 'concurrency': c, 'streams': len(res),
                              'ttft_ms_p50': round(1e3 * st.median(r[0] for r in res), 1),
                              'tpot_ms_p50': round(1e3 * st.median(r[1] for r in res), 2),
                              'tpot_ms_p90': round(1e3 * sorted(r[1] for r in res)[int(0.9 * len(res))], 2),
                              'tok_per_s': round(sum(r[2] for r in res) / wall, 0)}))


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', nargs='+', choices=['parity', 'speed'])
    ap.add_argument('--vllm', default='http://127.0.0.1:9093')
    ap.add_argument('--max-tokens', type=int, default=1000)
    ap.add_argument('--samples', type=int, default=4)
    ap.add_argument('--tokens', type=int, default=300)
    ap.add_argument('--rounds', type=int, default=2)
    ap.add_argument('--concurrency', type=lambda s: [int(x) for x in s.split(',')], default=[1, 4, 16, 64, 128])
    ap.add_argument('--engines', type=lambda s: s.split(','), default=['native', 'vllm'])
    args = ap.parse_args()
    from app import lm_native
    if 'native' in args.engines or 'parity' in args.what:
        await lm_native.get_engine()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600)) as session:
        if 'parity' in args.what:
            await parity(args, session)
        if 'speed' in args.what:
            await speed(args, session)


if __name__ == '__main__':
    asyncio.run(main())
