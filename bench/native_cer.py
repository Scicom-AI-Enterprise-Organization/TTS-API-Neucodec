"""Intelligibility A/B of two tts-api endpoints: the same eval set (bench/evalset.py), N samples per line, each wav
transcribed by an OpenAI-compatible Whisper endpoint (no local Whisper needed), CER per endpoint.

    STT_URL=... STT_URL_API=... STT_MODEL=... \
    python bench/native_cer.py --urls native=http://127.0.0.1:8001,split=http://127.0.0.1:8002 --samples 4 --out cer.json

STT_URL / STT_URL_API / STT_MODEL as in .env and bench/vc_encoder_probe.py (the AI Foundry STT proxy).
"""
import argparse, asyncio, json, os, re, sys, statistics
import aiohttp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cer_eval import gen_all, norm_text   # noqa: E402


def cer(ref: str, hyp: str) -> float:
    r, h = list(ref), list(hyp)
    prev = list(range(len(h) + 1))
    for i, a in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, b in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b))
        prev = cur
    return prev[-1] / max(1, len(r))


async def transcribe(manifest, conc=4):
    url = os.environ['STT_URL'].rstrip('/')
    url += '/audio/transcriptions' if url.endswith('/v1') else '/v1/audio/transcriptions'
    headers = {'Authorization': f"Bearer {os.environ['STT_URL_API']}"}
    model = os.environ['STT_MODEL']
    sem = asyncio.Semaphore(conc)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120), headers=headers) as s:
        async def one(m):
            async with sem:
                form = aiohttp.FormData()
                form.add_field('file', open(m['wav'], 'rb'), filename='a.wav', content_type='audio/wav')
                form.add_field('model', model)
                form.add_field('response_format', 'json')
                if m['lang']:
                    form.add_field('language', m['lang'])
                for attempt in range(3):
                    async with s.post(url, data=form) as r:
                        if r.status == 200:
                            hyp = (await r.json()).get('text', '')
                            break
                        err = f'HTTP {r.status}: {(await r.text())[:200]}'
                    await asyncio.sleep(2)
                else:
                    raise RuntimeError(err)
            ref_n, hyp_n = norm_text(m['text']), norm_text(hyp)
            return {**m, 'hyp': hyp, 'cer': cer(ref_n, hyp_n)}
        return await asyncio.gather(*[one(m) for m in manifest])


async def amain():
    ap = argparse.ArgumentParser()
    ap.add_argument('--urls', required=True, help='label=url,label=url')
    ap.add_argument('--samples', type=int, default=4)
    ap.add_argument('--wav-root', default='/work/cer-wavs')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    report = {}
    for pair in a.urls.split(','):
        label, url = pair.split('=', 1)
        manifest = await gen_all(url, os.path.join(a.wav_root, label), a.samples, 1024, 0.6)
        rows = await transcribe(manifest)
        cers = [r['cer'] for r in rows]
        groups = {}
        for r in rows:
            groups.setdefault(r['id'].split('_')[0], []).append(r['cer'])
        report[label] = {'n': len(rows), 'cer_mean': round(statistics.mean(cers), 4),
                         'cer_median': round(statistics.median(cers), 4),
                         'over_0.2': sum(c > 0.2 for c in cers),
                         'by_group': {k: round(statistics.mean(v), 4) for k, v in groups.items()},
                         'rows': [{k: r[k] for k in ('id', 'k', 'cer', 'hyp')} for r in rows]}
        print(json.dumps({k: v for k, v in report[label].items() if k != 'rows'} | {'label': label}), flush=True)
    json.dump(report, open(a.out, 'w'), indent=1, ensure_ascii=False)

if __name__ == '__main__':
    asyncio.run(amain())
