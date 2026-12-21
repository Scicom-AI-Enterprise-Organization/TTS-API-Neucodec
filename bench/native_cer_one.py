"""Many samples of ONE eval-set sentence on each endpoint, CER each (a closer look at a sentence that differed).

    STT_URL=... STT_URL_API=... STT_MODEL=... python bench/native_cer_one.py --id en_med_4 --samples 32 \
        --urls native=http://127.0.0.1:8001,split=http://127.0.0.1:8002
"""
import argparse, asyncio, collections, os, statistics, sys
import aiohttp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cer_eval import gen_one, lang_of   # noqa: E402
from evalset import EVAL_SET           # noqa: E402
from native_cer import transcribe      # noqa: E402


async def amain():
    ap = argparse.ArgumentParser()
    ap.add_argument('--id', required=True)
    ap.add_argument('--samples', type=int, default=32)
    ap.add_argument('--urls', required=True)
    ap.add_argument('--wav-root', default='/work/cer-one')
    a = ap.parse_args()
    _id, voice, text = next(e for e in EVAL_SET if e[0] == a.id)
    print('ref:', text)
    for pair in a.urls.split(','):
        label, url = pair.split('=', 1)
        os.makedirs(f'{a.wav_root}/{label}', exist_ok=True)
        sem = asyncio.Semaphore(4)
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as s:
            async def g(k):
                out = f'{a.wav_root}/{label}/{_id}_{k}.wav'
                async with sem:
                    await gen_one(s, url, text, voice, 1024, 0.6, out)
                return {'id': _id, 'k': k, 'voice': voice, 'text': text, 'lang': lang_of(_id), 'wav': out}
            manifest = await asyncio.gather(*[g(k) for k in range(a.samples)])
        rows = await transcribe(manifest)
        cers = [r['cer'] for r in rows]
        starts = collections.Counter(' '.join(r['hyp'].split()[:2]) for r in rows)
        print(f"{label}: mean CER {statistics.mean(cers):.4f}  over 0.1: {sum(c > 0.1 for c in cers)}/{len(cers)}  "
              f"openings {dict(starts.most_common())}", flush=True)

asyncio.run(amain())
