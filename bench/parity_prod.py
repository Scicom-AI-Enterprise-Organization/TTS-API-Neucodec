"""Does a new tts-api answer like the one serving? Same requests to both, compared field by field.

    python bench/parity_prod.py --a http://tts-api.speech.svc.cluster.local:8000 --b http://127.0.0.1:8001 --out p.json

Exact (must be identical):
  GET /v1/audio/speaker; /v1/audio/normalize in the deterministic modes (rule, spoken); for response_format=tokens
  with return_prompt, the normalized text and the EXACT prompt the LM sees (every voice, mode, language); the
  interleave turn texts and the second turn's prompt with its speech tokens masked; error statuses and bodies;
  response content types and header names; WAV headers.
Statistical (sampling differs run to run on either side): token counts and audio durations, reported side by side.
LLM-mode normalization calls gemma, which can vary between calls: both sides are run twice and the A/A agreement
is the bar the A/B agreement is held to.
"""
import argparse, asyncio, json, re, struct, uuid
import aiohttp

TEXTS = [
    ('en', 'Hello! How can I help you today?'),
    ('en', 'Your balance is RM1,250.50 and the next payment of RM300 is due on 15/01/2027.'),
    ('en', 'Please call 03-2241 1234 or email support@tm.com.my before 5:30pm.'),
    ('en', 'The unit is at 17-1, Jalan 9/23E, Taman Sri Bahagia, 53300 Kuala Lumpur.'),
    ('en', 'Is your order number A12-5590? I can check it for you.'),
    ('en', '**Note:** the 3 steps are: 1) restart, 2) wait 30 seconds, 3) try again.'),
    ('ms', 'Terima kasih kerana menghubungi kami. Baki akaun anda ialah RM89.90.'),
    ('ms', 'Pembayaran sebanyak 2,500 ringgit perlu dibuat sebelum 1 Februari 2027.'),
    ('ms', 'Boleh saya dapatkan nombor kad pengenalan anda, contohnya 900101-14-5678?'),
    ('zh', '您好，请问有什么可以帮您？您的账单金额是一百二十五令吉。'),
    ('zh', '您的订单号是 TM-20261221，预计三到五个工作日送达。'),
    ('mixed', 'Okay, so your unifi package is 300Mbps, harga dia RM139 sebulan, ya?'),
]
VOICES = ['TM_English_Normal', 'TM_Malay', 'TM_Mandarin', 'TM_English', 'husein', 'idayu']
SPEECH = re.compile(r'<\|s_\d+\|>')
# a stored turn's audio is sampled, so its token COUNT differs run to run: collapse each run of speech tokens
SPEECH_RUN = re.compile('(?:' + SPEECH.pattern + ')+')


async def post(s, base, path, **kw):
    async with s.post(base + path, **kw) as r:
        body = await r.read()
        return r.status, dict(r.headers), body


async def get(s, base, path):
    async with s.get(base + path) as r:
        return r.status, dict(r.headers), await r.read()


def js(b):
    try:
        return json.loads(b)
    except Exception:
        return b.decode(errors='replace')[:300]


async def both(fn, a, b):
    return await asyncio.gather(fn(a), fn(b))


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--a', required=True, help='the serving tts-api')
    ap.add_argument('--b', required=True, help='the candidate')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    A, B = args.a.rstrip('/'), args.b.rstrip('/')
    res = {'exact': {}, 'stats': {}, 'diffs': []}

    def check(name, va, vb, detail=None):
        ok = va == vb
        res['exact'].setdefault(name, [0, 0])
        res['exact'][name][0 if ok else 1] += 1
        if not ok:
            res['diffs'].append({'check': name, 'detail': detail, 'a': va, 'b': vb})
        return ok

    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as s:
        # 1. speakers
        (sa, _, ba), (sb, _, bb) = await both(lambda u: get(s, u, '/v1/audio/speaker'), A, B)
        check('speaker list', (sa, js(ba)), (sb, js(bb)))

        # 2. normalize, deterministic modes
        for mode in ('rule', 'spoken'):
            for lang, t in TEXTS:
                body = {'input': t, 'mode': mode}
                (sa, _, ba), (sb, _, bb) = await both(lambda u: post(s, u, '/v1/audio/normalize', json=body), A, B)
                check(f'normalize mode={mode}', (sa, js(ba)), (sb, js(bb)), t)

        # 3. normalize, llm mode: A/A vs A/B agreement
        aa = ab = 0
        for lang, t in TEXTS:
            body = {'input': t, 'mode': 'llm'}
            a1, a2, b1 = await asyncio.gather(post(s, A, '/v1/audio/normalize', json=body),
                                              post(s, A, '/v1/audio/normalize', json=body),
                                              post(s, B, '/v1/audio/normalize', json=body))
            aa += js(a1[2]) == js(a2[2])
            ab += js(a1[2]) == js(b1[2]) or js(a2[2]) == js(b1[2])
            if a1[0] != b1[0]:
                res['diffs'].append({'check': 'normalize llm status', 'detail': t, 'a': a1[0], 'b': b1[0]})
        res['stats']['normalize llm agreement'] = {'A vs A': f'{aa}/{len(TEXTS)}', 'A vs B': f'{ab}/{len(TEXTS)}'}

        # 4. tokens + return_prompt: the exact prompt, every voice x deterministic mode; token counts
        ntok = {'a': [], 'b': []}
        for mode in ('spoken', 'rule'):
            for i, (lang, t) in enumerate(TEXTS):
                v = VOICES[i % len(VOICES)]
                body = {'input': t, 'voice': v, 'mode': mode, 'response_format': 'tokens', 'return_prompt': True}
                (sa, _, ba), (sb, _, bb) = await both(lambda u: post(s, u, '/v1/audio/speech', json=body), A, B)
                ja, jb = js(ba), js(bb)
                if sa != 200 or sb != 200:
                    check('tokens status', sa, sb, t)
                    continue
                check('tokens: normalized text', ja.get('normalized'), jb.get('normalized'), f'{v} {mode} {t}')
                check('tokens: LM prompt', ja.get('prompt'), jb.get('prompt'), f'{v} {mode} {t}')
                check('tokens: response keys', sorted(ja), sorted(jb), t)
                check('tokens: finish_reason', ja.get('finish_reason'), jb.get('finish_reason'), t)
                ntok['a'].append(ja.get('n_tokens'))
                ntok['b'].append(jb.get('n_tokens'))
        res['stats']['tokens per request (mean)'] = {k: round(sum(v) / max(1, len(v)), 1) for k, v in ntok.items()}

        # 5. interleave: two turns under one id, then the stored turns and the second prompt
        for v in ('TM_English_Normal', 'TM_Malay'):
            ids = {u: f'parity-{uuid.uuid4().hex[:12]}' for u in (A, B)}
            turns = ['Hi, thanks for calling unifi.', 'How may I help you with your account today?']
            prompts = {}
            for u in (A, B):
                for t in turns:
                    st, _, bd = await post(s, u, '/v1/audio/speech', json={
                        'input': t, 'voice': v, 'mode': 'spoken', 'response_format': 'tokens', 'return_prompt': True,
                        'interleave_id': ids[u]})
                    prompts.setdefault(u, []).append(SPEECH_RUN.sub('<S>', js(bd).get('prompt', '')) if st == 200 else st)
            check('interleave: turn prompts (speech tokens masked)', prompts[A], prompts[B], v)
            got = {}
            for u in (A, B):
                st, _, bd = await get(s, u, f'/v1/audio/interleave/{ids[u]}')
                j = js(bd)
                got[u] = (st, sorted(j) if isinstance(j, dict) else j,
                          [t.get('text') for t in j.get('turns', [])] if isinstance(j, dict) else None)
                async with s.delete(f'{u}/v1/audio/interleave/{ids[u]}') as r:
                    got[u] += (r.status,)
            check('interleave: stored state + delete', got[A], got[B], v)

        # 6. audio: formats, streaming, SSE; content type, header names, WAV header; durations
        dur = {}
        skip_h = {'date', 'server', 'content-length', 'x-request-id', 'traceparent', 'x-trace-id'}
        for fmt, stream, sf in [('wav', True, 'audio'), ('wav', False, 'audio'), ('pcm', True, 'audio'),
                                ('pcm', False, 'audio'), ('pcm', True, 'sse')]:
            for lang, t in TEXTS[:6]:
                body = {'input': t, 'voice': 'TM_English_Normal', 'response_format': fmt, 'stream': stream,
                        'stream_format': sf, 'mode': 'spoken'}
                (sa, ha, ba), (sb, hb, bb) = await both(lambda u: post(s, u, '/v1/audio/speech', json=body), A, B)
                key = f'{fmt} stream={stream} {sf}'
                check(f'audio {key}: status', sa, sb, t)
                check(f'audio {key}: content-type', ha.get('Content-Type'), hb.get('Content-Type'), t)
                check(f'audio {key}: header names', sorted(k.lower() for k in ha if k.lower() not in skip_h),
                      sorted(k.lower() for k in hb if k.lower() not in skip_h), t)
                if fmt == 'wav' and sa == sb == 200:
                    hdr = lambda x: struct.unpack('<4sI4s4sIHHIIHH', x[:36])[5:]  # noqa: E731  fmt, ch, sr, ..., bits
                    check(f'audio {key}: WAV header', hdr(ba), hdr(bb), t)
                if sf == 'sse':
                    ev = lambda x: sorted({json.loads(l[6:]).get('type', '?') for l in x.decode().splitlines()  # noqa
                                           if l.startswith('data: ') and l[6:].strip().startswith('{')})
                    check(f'audio {key}: SSE event types', ev(ba), ev(bb), t)
                else:
                    n = lambda x: (len(x) - (44 if fmt == 'wav' else 0)) / 48000  # noqa: E731
                    dur.setdefault(key, {'a': [], 'b': []})
                    dur[key]['a'].append(n(ba))
                    dur[key]['b'].append(n(bb))
        res['stats']['audio seconds (mean)'] = {k: {s_: round(sum(v) / len(v), 2) for s_, v in d.items()}
                                                for k, d in dur.items()}

        # 7. errors
        bad = [{'input': 'hi', 'voice': 'nobody'}, {'input': ''}, {'input': 'hi', 'response_format': 'mp3'},
               {'input': 'hi', 'max_retain_interleave': 99}, {'input': 'x' * 3000, 'prompt': 'y' * 2500}]
        for body in bad:
            (sa, _, ba), (sb, _, bb) = await both(lambda u: post(s, u, '/v1/audio/speech', json=body), A, B)
            check('errors: status + body', (sa, js(ba)), (sb, js(bb)), json.dumps(body)[:80])
        (sa, _, ba), (sb, _, bb) = await both(lambda u: get(s, u, '/v1/audio/interleave/parity-missing'), A, B)
        check('errors: unknown interleave id', (sa, js(ba)), (sb, js(bb)))

        # 8. VC: a reference made by A, cloned on both; status, type, header names, durations
        ref_text = 'Thank you for calling, my name is Aina and I will be assisting you today.'
        st, _, ref = await post(s, A, '/v1/audio/speech', json={'input': ref_text, 'voice': 'TM_English_Normal',
                                                               'response_format': 'wav', 'stream': False})
        vdur = {'a': [], 'b': []}
        for gen in ['Your payment has been received, thank you.', 'Boleh saya bantu anda dengan perkara lain?']:
            for fmt, stream in [('wav', False), ('pcm', True)]:
                async def vc(u):
                    form = aiohttp.FormData()
                    form.add_field('reference_audio', ref, filename='ref.wav', content_type='audio/wav')
                    for k, v_ in [('reference_text', ref_text), ('generate_text', gen), ('response_format', fmt),
                                  ('stream', str(stream).lower())]:
                        form.add_field(k, v_)
                    return await post(s, u, '/v1/audio/vc', data=form)
                (sa, ha, ba), (sb, hb, bb) = await both(vc, A, B)
                check(f'vc {fmt} stream={stream}: status', sa, sb, gen)
                check(f'vc {fmt} stream={stream}: content-type', ha.get('Content-Type'), hb.get('Content-Type'), gen)
                vdur['a'].append(len(ba) / 48000)
                vdur['b'].append(len(bb) / 48000)
        res['stats']['vc audio seconds (mean)'] = {k: round(sum(v) / len(v), 2) for k, v in vdur.items()}

    res['summary'] = {k: f'{v[0]}/{v[0] + v[1]} identical' for k, v in res['exact'].items()}
    json.dump(res, open(args.out, 'w'), indent=1, ensure_ascii=False)
    for k, v in res['summary'].items():
        print(f'{k:60s} {v}')
    print(json.dumps(res['stats'], ensure_ascii=False))
    print(f'DIFFS {len(res["diffs"])}')
    for d in res['diffs'][:15]:
        print(json.dumps(d, ensure_ascii=False)[:400])


asyncio.run(main())
