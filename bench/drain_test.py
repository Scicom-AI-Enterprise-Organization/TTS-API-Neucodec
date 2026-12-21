"""Graceful drain: N long streaming requests in flight when the launcher gets SIGTERM must all finish whole.
Run beside `python -m app.serve_fused` (pid in argv[1]) on :8001."""
import asyncio, os, signal, sys, time, aiohttp
URL = 'http://127.0.0.1:8001'
TEXT = ('Thank you for calling. Your account balance is one thousand two hundred ringgit and fifty sen, and the next '
        'payment of three hundred ringgit is due on the fifteenth of January. Is there anything else I can help with?')
async def one(s, i, out):
    t = time.time()
    try:
        async with s.post(f'{URL}/v1/audio/speech', json={'input': TEXT, 'voice': 'husein', 'response_format': 'pcm',
                                                         'stream': True}) as r:
            n = 0
            async for c in r.content.iter_any():
                n += len(c)
            out.append((i, r.status, n / 48000, time.time() - t))
    except Exception as e:
        out.append((i, f'error {type(e).__name__}', 0, time.time() - t))
async def main(pid, n=16):
    out = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as s:
        tasks = [asyncio.create_task(one(s, i, out)) for i in range(n)]
        await asyncio.sleep(0.6)
        os.kill(pid, signal.SIGTERM)
        print('SIGTERM sent', flush=True)
        ready = []
        for _ in range(4):
            await asyncio.sleep(1)
            try:
                async with s.get(f'{URL}/ready') as r:
                    ready.append(r.status)
            except Exception as e:
                ready.append(type(e).__name__)
        await asyncio.gather(*tasks)
    print('ready during grace:', ready)
    for row in sorted(out):
        print(row)
    ok = [o for o in out if o[1] == 200 and o[2] > 5]
    print(f'RESULT {len(ok)}/{n} in-flight streams finished whole (>5 s of audio each)')
asyncio.run(main(int(sys.argv[1])))
