"""Smallest run of app/lm_native's Engine: one greedy request, synchronous errors (CUDA_LAUNCH_BLOCKING=1)."""
import os, sys, threading, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from transformers import AutoTokenizer
from app.lm_native.engine import Engine
path = open('/work/model.path').read().strip()
tok = AutoTokenizer.from_pretrained(path)
eng = Engine(path, tok, cuda_graph=os.environ.get('G', '1') == '1', max_seqs=int(os.environ.get('S', '8')), kv_gb=float(os.environ.get('KV', '4')))
done = threading.Event(); out = []
def sink(t, fr):
    out.append(t)
    if fr: print('finish', fr); done.set()
ids = tok('<|im_start|>TM_Malay: Terima kasih kerana menghubungi kami.<|speech_start|>').input_ids
t = time.perf_counter(); eng.submit(ids, 200, 0.0, 1.15, sink); done.wait(120)
print(len(out), 'tokens in', round(time.perf_counter() - t, 3), 's:', ''.join(out)[:200])
