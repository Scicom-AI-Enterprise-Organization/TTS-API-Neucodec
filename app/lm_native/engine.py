"""Continuous-batching engine for the TTS LM: one scheduler thread, one forward per step, CPU overlapped with GPU.

A step carries every running sequence's next decode token plus prefill chunks of newly admitted prompts (up to
`prefill_budget` tokens), so a new request never waits for the others to finish, and the others never stop for it
for more than one step. A decode-only step (the steady state) replays one CUDA graph per bucket of batch sizes that
holds the whole forward AND the sampler; a step with prefill runs eagerly. Decode attention is FlashInfer's
trtllm-gen kernel (vLLM's choice on Blackwell), which reads the block table and sequence lengths from device tensors:
nothing to plan per step. A step's only host inputs are its rows and positions (pinned, async copies); the graph
derives tokens, block tables, KV slots and lengths from them on the device.

Asynchronous, like vLLM's async scheduling: sampled tokens never travel to the CPU to feed the next step. Each
sequence owns a row; sampling writes its token to `cur_tok[row]` (and marks `penalty[row, token]`), and the next
step's embedding reads `cur_tok[rows]` on the device. So step N+1 is launched before step N's tokens are read back:
the readback (a pinned-memory copy + event) is processed one step behind, and that is where EOS is noticed, text is
emitted and finished sequences are retired. A sequence that hit EOS runs one wasted step (its token is dropped);
max_tokens is counted at launch, so it never overshoots. Pages and rows of a retired sequence are freed only after
the step already in flight (which may still write its KV) has completed.

Sampling is vLLM's (V1 sampler), so the served LM behaves as it did behind vLLM:
  repetition penalty over the prompt's and the output's tokens (logit / p if > 0 else logit * p),
  then temperature (greedy below 1e-5), then softmax and an exponential race (argmax p / Exp(1)).
No top-k / top-p: tts-api never sends them, and vLLM's defaults leave them off.
Stops on the checkpoint's EOS ids (generation_config.json) or max_tokens; EOS is not part of the text.

KV pages are reserved for prompt + max_tokens when a request is admitted, so a running sequence never runs out of
pages mid-stream (no preemption). Requests that do not fit wait in the queue.
"""
from __future__ import annotations

import collections
import json
import logging
import math
import os
import threading
import time
from dataclasses import dataclass, field

import flashinfer
import numpy as np
import torch

from app.lm_native.model import Qwen3
from app.speech_tokens import delta

log = logging.getLogger('lm_native')
PROFILE = os.environ.get('LM_PROFILE', '') == '1'  # per-2 s window: steps/s, batch, tokens/s, loop time split


@dataclass
class Seq:
    prompt: list[int]
    max_tokens: int
    temperature: float
    repetition_penalty: float
    sink: object                      # callable(text_delta, finish_reason | None): see Engine.dispatch
    out: list[int] = field(default_factory=list)
    pages: list[int] = field(default_factory=list)
    row: int = -1                     # row in cur_tok / penalty / sampling params
    prefilled: int = 0                # prompt tokens launched
    launched: int = 0                 # sampled tokens launched (the last one sits in cur_tok[row])
    finished: str | None = None
    aborted: bool = False
    t_submit: float = 0.0
    t_first: float = 0.0
    buf: list = field(default_factory=list)  # text not yet handed to the sink (LM_EMIT_EVERY)
    cbuf: list = field(default_factory=list)  # and its speech codes


def bucket_sizes(max_seqs: int) -> list[int]:
    out = []
    for b in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256):
        if b >= max_seqs:
            out.append(max_seqs)
            break
        out.append(b)
    return sorted(set(out))


class PinnedRing:
    """Host-to-device copies without a stream sync. A copy from pageable memory makes CUDA wait for the stream to
    drain first, so every step (or admission) would wait for the step in flight; a copy from pinned memory does
    not. Arrays are staged into one pinned arena, used round-robin; a slot is rewritten only after `size` bytes more
    have been staged, by when its copy (a step or two back) has long completed."""

    def __init__(self, size: int = 32 << 20):
        self.buf = torch.empty(size, dtype=torch.uint8).pin_memory()
        self.off = 0

    def to(self, data, dtype: torch.dtype, device) -> torch.Tensor:
        a = np.asarray(data, dtype={torch.int32: np.int32, torch.int64: np.int64}[dtype])
        n = (a.nbytes + 63) // 64 * 64
        if self.off + n > self.buf.numel():
            self.off = 0
        host = self.buf[self.off:self.off + a.nbytes].view(dtype)
        self.off += n
        host.numpy()[:] = a
        return host.to(device, non_blocking=True)

    def host(self, data, dtype: torch.dtype) -> torch.Tensor:
        """A pinned CPU tensor (for FlashInfer's plan, which reads it on the host and copies it asynchronously)."""
        a = np.asarray(data, dtype={torch.int32: np.int32, torch.int64: np.int64}[dtype])
        n = (a.nbytes + 63) // 64 * 64
        if self.off + n > self.buf.numel():
            self.off = 0
        host = self.buf[self.off:self.off + a.nbytes].view(dtype)
        self.off += n
        host.numpy()[:] = a
        return host


@dataclass
class Pending:
    """A launched step whose sampled tokens are on their way to the host."""
    event: torch.cuda.Event
    host: torch.Tensor                # pinned int64 [n]
    seqs: list[Seq]


class Engine:
    def __init__(self, model_path: str, tokenizer, *, device='cuda', max_seqs=128, kv_gb=16.0, page_size=16,
                 max_model_len=8192, prefill_budget=8192, cuda_graph=True):
        self.device = torch.device(device)
        if self.device.index is None:
            self.device = torch.device('cuda', torch.cuda.current_device())
        torch.cuda.set_device(self.device)
        self.tok = tokenizer
        self.max_seqs, self.page_size, self.max_model_len = max_seqs, page_size, max_model_len
        self.prefill_budget = prefill_budget
        # Delivery. dispatch=None: every sink is called on the engine thread, one call per token. With dispatch
        # (e.g. loop.call_soon_threadsafe), each step's deliveries go out as ONE callback run by dispatch, and a
        # stream's tokens are handed over every `emit_every` tokens (its first token and its finish at once).
        # Inside tts-api one cross-thread callback per token per stream (~11k/s at 64 streams) kept the event
        # loop, which shares the GIL with this thread, busy enough to slow the engine's own Python.
        self.dispatch = None
        self.emit_every = int(os.environ.get('LM_EMIT_EVERY', '4'))
        # Prefill graphs: a step that admits ONE prompt (the common case under load) replays a graph of its length
        # bucket instead of launching ~300 kernels from Python. Empty = all prompts eager.
        self.prefill_buckets = sorted(int(x) for x in os.environ.get(
            'LM_PREFILL_GRAPHS', '16,32,64,128,256,512').replace(',', ' ').split())
        self.prefill_graphs = {}
        self._wev = {}                  # FlashInfer wrapper -> event of the last step that ran it (see _plan_safe)
        self._used = []                 # wrappers planned in the step being built
        t0 = time.perf_counter()
        self.m = m = Qwen3(model_path, self.device)
        gc = os.path.join(model_path, 'generation_config.json')
        eos = json.load(open(gc)).get('eos_token_id') if os.path.exists(gc) else None
        eos = eos if eos is not None else m.cfg.get('eos_token_id')
        self.eos = set(eos if isinstance(eos, list) else [eos])
        per_page = m.L * 2 * page_size * m.hkv * m.d * 2
        self.n_pages = int(kv_gb * (1 << 30) // per_page)
        m.alloc_kv(self.n_pages, page_size)
        # page 0 takes the KV writes of CUDA-graph padding rows; never handed to a sequence
        self.free_pages = collections.deque(range(1, self.n_pages))
        self.free_rows = collections.deque(range(max_seqs))
        R, dev = max_seqs + 1, self.device            # row max_seqs = scratch row of padding rows
        self.scratch = max_seqs
        self.penalty = torch.zeros(R, m.vocab, dtype=torch.bool, device=dev)
        self.cur_tok = torch.zeros(R, dtype=torch.int64, device=dev)
        self.rep_t = torch.ones(R, dtype=torch.float32, device=dev)
        self.temp_t = torch.ones(R, dtype=torch.float32, device=dev)
        self.true_ = torch.ones((), dtype=torch.bool, device=dev)  # a device True: no host copy inside a graph
        self.texts = self._token_texts()
        # id -> speech code N for <|s_N|> tokens, -1 for anything else: deliveries carry the codes (Delta)
        self.code_of = np.full(self.m.vocab, -1, dtype=np.int64)
        for i, a in self.tok.added_tokens_decoder.items():
            if i < self.m.vocab and a.content.startswith('<|s_') and a.content.endswith('|>') and a.content[4:-2].isdigit():
                self.code_of[i] = int(a.content[4:-2])
        self.max_pages_seq = math.ceil(max_model_len / page_size)
        self.block_table = torch.zeros(R, self.max_pages_seq, dtype=torch.int32, device=dev)  # scratch row: page 0
        self.scale = 1.0 / math.sqrt(m.d)

        self.ws = torch.empty(256 << 20, dtype=torch.uint8, device=dev)
        self.ws_decode = torch.zeros(128 << 20, dtype=torch.uint8, device=dev)  # trtllm-gen wants it zeroed
        self.prefill_w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(self.ws, 'NHD', backend='fa2')
        self.stream = torch.cuda.Stream(device=dev)
        # pinned staging, a ring deep enough that no buffer is rewritten while a copy from it may be in flight
        self.host_bufs = [torch.empty(max_seqs + prefill_budget, dtype=torch.int64).pin_memory() for _ in range(4)]
        self.host_i = 0
        self.stage = [torch.empty(2, max_seqs, dtype=torch.int64).pin_memory() for _ in range(4)]
        self.stage_i = 0
        self.pin = PinnedRing()

        self.inbox: collections.deque[Seq] = collections.deque()
        self.waiting: collections.deque[Seq] = collections.deque()
        self.running: list[Seq] = []
        self.pending: collections.deque[Pending] = collections.deque()
        # finished sequences, each with the event of the last step launched before it retired: its pages and row
        # are freed once that step (and so every step that could still touch them) has completed
        self.retired: list[tuple[Seq, torch.cuda.Event | None]] = []
        self.last_event: torch.cuda.Event | None = None
        self.cv = threading.Condition()
        self.stop = False
        self.alive = True
        self.n_steps = 0
        self.n_tokens = 0
        self.n_prompt_tokens = 0    # /metrics (app/metrics.py) reads these at scrape time
        self.n_finished = 0
        self.graphs: dict[int, tuple] = {}
        self._bucket_for: dict[int, int] = {}
        self._prof = [0, 0.0, 0.0, 0, 0, time.perf_counter(), 0]
        self._fine = collections.Counter()  # steps launch emit rows tokens t0 idle-waits
        if cuda_graph:
            with torch.cuda.stream(self.stream):
                self._capture()
        log.info(f'lm_native: {model_path} loaded in {time.perf_counter() - t0:.1f}s, KV {self.n_pages} pages x '
                 f'{page_size} = {self.n_pages * page_size} tokens ({kv_gb} GiB), max_seqs {max_seqs}, graphs '
                 f'{sorted(self.graphs)}')
        self.thread = threading.Thread(target=self._loop, name='lm-native', daemon=True)
        self.thread.start()

    # ------------------------------------------------------------------ text
    def _token_texts(self) -> list[str | None]:
        """id -> text the way vLLM's detokenizer (skip_special_tokens) emits it for the ids this LM produces:
        added non-special tokens (<|s_N|>, ...) verbatim, special tokens as '', anything else decoded alone."""
        texts: list[str | None] = [None] * self.m.vocab
        for i, a in self.tok.added_tokens_decoder.items():
            if i < len(texts):
                texts[i] = '' if a.special else a.content
        return texts

    def text_of(self, i: int) -> str:
        t = self.texts[i]
        if t is None:
            t = self.texts[i] = self.tok.decode([i], skip_special_tokens=True)
        return t

    # ------------------------------------------------------------------ API (any thread)
    def submit(self, prompt: list[int], max_tokens: int, temperature: float, repetition_penalty: float,
               sink) -> Seq:
        room = self.max_model_len - len(prompt)
        if room < 1:
            raise ValueError(f'prompt is {len(prompt)} tokens, the model takes {self.max_model_len}')
        s = Seq(prompt, max(1, min(int(max_tokens), room)), float(temperature), float(repetition_penalty), sink,
                t_submit=time.perf_counter())
        with self.cv:
            self.inbox.append(s)
            self.n_prompt_tokens += len(prompt)
            self.cv.notify()
        return s

    def abort(self, s: Seq) -> None:
        s.aborted = True
        with self.cv:
            self.cv.notify()

    def shutdown(self) -> None:
        with self.cv:
            self.stop = True
            self.cv.notify()
        self.thread.join(timeout=10)

    def load(self) -> dict:
        return {'running': len(self.running), 'waiting': len(self.waiting) + len(self.inbox),
                'free_pages': len(self.free_pages), 'steps': self.n_steps}

    # ------------------------------------------------------------------ scheduling
    def _admit(self) -> None:
        while self.waiting and self.free_rows:
            s = self.waiting[0]
            if s.aborted:
                self.waiting.popleft()
                continue
            need = math.ceil((len(s.prompt) + s.max_tokens) / self.page_size)
            if need > len(self.free_pages):
                return
            self.waiting.popleft()
            s.pages = [self.free_pages.popleft() for _ in range(need)]
            s.row = r = self.free_rows.popleft()
            # on the engine stream, so they land before this sequence's first step reads them
            self.block_table[r, :need] = self.pin.to(s.pages, torch.int32, self.device)
            self.penalty[r].zero_()
            self.penalty[r].index_fill_(0, self.pin.to(s.prompt, torch.int64, self.device), True)
            self.rep_t[r] = s.repetition_penalty
            self.temp_t[r] = s.temperature
            self.running.append(s)

    def _retire(self, s: Seq) -> None:
        self.n_finished += 1
        if s in self.running:
            self.running.remove(s)
        self.retired.append((s, self.last_event))

    def _free_retired(self) -> None:
        keep = []
        for s, ev in self.retired:
            if ev is not None and not ev.query():
                keep.append((s, ev))
                continue
            self.free_pages.extend(s.pages)
            s.pages = []
            if s.row >= 0:
                self.free_rows.append(s.row)
                s.row = -1
        self.retired = keep

    def _loop(self) -> None:
        try:
            with torch.cuda.stream(self.stream):
                while True:
                    with self.cv:
                        while not (self.stop or self.inbox or self.pending or self.running or self.retired or
                                   (self.waiting and self.free_rows)):
                            if PROFILE:
                                self._prof[6] += 1
                            self.cv.wait()
                        if self.stop:
                            break
                        while self.inbox:
                            self.waiting.append(self.inbox.popleft())
                    t0 = time.perf_counter()
                    for s in [s for s in self.running if s.aborted]:
                        s.finished = 'abort'
                        self._retire(s)
                    if self.retired:
                        self._free_retired()
                    if PROFILE:
                        self._fine['retire'] += time.perf_counter() - t0
                    self._admit()
                    if PROFILE:
                        self._fine['admit'] += time.perf_counter() - t0
                    launched = self._launch()
                    t1 = time.perf_counter()
                    # read back the step before this one (or this one, when nothing else was launched)
                    if self.pending and (len(self.pending) > 1 or not launched):
                        self._process(self.pending.popleft())
                    if PROFILE and launched:
                        self._profile(t1 - t0, time.perf_counter() - t1)
                    if not launched and not self.pending and (self.retired or (self.waiting and not self.running)):
                        time.sleep(0.0005)  # waiting on retired pages to come free, or on room for the queue
        except Exception as e:  # noqa: BLE001
            log.exception(f'lm_native engine died: {e}')
            self.alive = False
            self._emit([(s.sink, '', f'error: {e}') for s in list(self.running) + list(self.waiting) + list(self.inbox)])
        finally:
            self.alive = False

    def _profile(self, cpu, other):
        p = self._prof
        p[0] += 1
        p[1] += cpu
        p[2] += other
        p[3] += len(self.running)
        now = time.perf_counter()
        if now - p[5] >= 2.0:
            dt, n = now - p[5], max(1, p[0])
            print(f'lm: {p[0] / dt:.0f} steps/s, batch {p[3] / n:.1f}, {(self.n_tokens - p[4]) / dt:.0f} tok/s, '
                  f'loop busy {100 * (p[1] + p[2]) / dt:.0f}% (launch {1e3 * p[1] / n:.2f} + readback {1e3 * p[2] / n:.2f}'
                  f' ms/step), idle waits {p[6]}, waiting {len(self.waiting)}; ms/step '
                  + ' '.join(f'{k}={1e3 * v / n:.2f}' for k, v in sorted(self._fine.items())), flush=True)
            self._fine.clear()
            self._prof = [0, 0.0, 0.0, 0, self.n_tokens, now, 0]

    def _launch(self) -> bool:
        """Build and launch one step for every runnable sequence. Returns False when nothing could run.

        Decode rows (one token each) always go through the CUDA graph of their batch bucket; prompt chunks go
        through a separate eager forward right after it. Mixing them into one eager forward, as this did first,
        made every step that admitted a request (~50/s under load) launch the whole model kernel by kernel for
        every running stream too: ~2.5 ms of CPU per step, which capped the step rate in the app. Now the CPU
        launches the prompt's kernels while the GPU is still running the decode graph."""
        ps = self.page_size
        dec, pre = [], []                    # decode rows; (row, start, n, completes) prompt chunks
        budget = self.prefill_budget
        for s in self.running:
            if s.prefilled < len(s.prompt):            # (rest of) the prompt, chunked
                if budget <= 0:
                    continue
                n = min(len(s.prompt) - s.prefilled, budget)
                budget -= n
                start = s.prefilled
                s.prefilled += n
                pre.append((s, start, n, s.prefilled == len(s.prompt)))
            elif s.launched < s.max_tokens:            # one decode token: the last sampled one, on the device
                dec.append(s)
        if not dec and not pre:
            return False
        if PROFILE:
            _l = time.perf_counter()
        toks, sampled = [], []
        if dec and len(dec) in self._bucket_for:      # empty when graphs are off
            toks.append(self._decode_graph(dec))
            sampled += dec
        elif dec:                                      # no graphs: decode rows through the eager forward
            pre = [(s, len(s.prompt) + s.launched - 1, 1, True) for s in dec] + pre
        if len(pre) == 1 and pre[0][3] and self.prefill_graphs and pre[0][2] <= self.prefill_buckets[-1]:
            s, start, n, _ = pre[0]
            toks.append(self._prefill_graph(s, start, n))
            sampled.append(s)
        elif pre:
            tok = self._eager(pre)
            if tok is not None:
                toks.append(tok)
                sampled += [s for s, _, _, done in pre if done]
        if PROFILE:
            _m = time.perf_counter()
            self._fine['forwards'] += _m - _l
        for s in sampled:
            s.launched += 1
        self.n_steps += 1
        host = None
        if sampled:
            host = self.host_bufs[self.host_i][:len(sampled)]
            self.host_i = (self.host_i + 1) % len(self.host_bufs)
            o = 0
            for tk in toks:
                host[o:o + len(tk)].copy_(tk, non_blocking=True)
                o += len(tk)
        ev = torch.cuda.Event()
        ev.record()
        self.last_event = ev
        for w in self._used:
            self._wev[w] = ev
        self._used.clear()
        if host is not None:
            self.pending.append(Pending(ev, host, sampled))
        if PROFILE:
            self._fine['tail'] += time.perf_counter() - _m
        return True

    def _decode_graph(self, rows: list) -> torch.Tensor:
        """One decode token for each row, by replaying the graph of the batch bucket. Returns the tokens [B]."""
        B = len(rows)
        bs = self._bucket_for[B]
        g, b_in, b_tok, keep = self.graphs[bs]
        st = self.stage[self.stage_i]
        self.stage_i = (self.stage_i + 1) % len(self.stage)
        st.numpy()[0, :B] = [s.row for s in rows]
        st.numpy()[1, :B] = [len(s.prompt) + s.launched - 1 for s in rows]
        st[0, B:bs] = self.scratch                 # padding rows: scratch row, position 0, page 0
        st[1, B:bs] = 0
        if PROFILE:
            _r = time.perf_counter()
        b_in.copy_(st[:, :bs], non_blocking=True)
        if PROFILE:
            self._fine['h2d'] += time.perf_counter() - _r
            _r = time.perf_counter()
        g.replay()
        if PROFILE:
            self._fine['replay'] += time.perf_counter() - _r
        return b_tok[:B]

    def _eager(self, chunks: list):
        """One eager forward over (seq, start, n, sample) chunks: prompt chunks, and decode tokens (n=1, start =
        the last sampled token's position, input read from cur_tok) when there are no graphs. Returns the tokens
        of the chunks that sample, in order, or None."""
        if PROFILE:
            _e = time.perf_counter()
        ps, dev, i32 = self.page_size, self.device, torch.int32
        t = lambda x, dt=i32: self.pin.to(x, dt, dev)  # noqa: E731
        h = lambda x: self.pin.host(x, i32)  # noqa: E731
        ids, pos, qo, kv_indptr, kv_idx, kv_last, dec_tok, samp = [], [], [0], [0], [], [], [], []
        for i, (s, start, n, sample) in enumerate(chunks):
            if start >= len(s.prompt):                 # a decode token: its input is on the device
                dec_tok.append((qo[-1], s.row))
                ids.append(0)
            else:
                ids += s.prompt[start:start + n]
            if sample:
                samp.append(i)
            pos += range(start, start + n)
            kv_len = start + n
            np_ = (kv_len + ps - 1) // ps
            kv_idx += s.pages[:np_]
            kv_indptr.append(kv_indptr[-1] + np_)
            kv_last.append(kv_len - (np_ - 1) * ps)
            qo.append(qo[-1] + n)
        T = len(ids)
        ids_d = t(ids, torch.int64)
        if dec_tok:
            ix, rw = zip(*dec_tok)
            ids_d[t(list(ix), torch.int64)] = self.cur_tok[t(list(rw), torch.int64)]
        slots = t([c[0].pages[p // ps] * ps + p % ps for c, a in zip(chunks, qo) for p in range(c[1], c[1] + c[2])],
                  torch.int64)
        self._plan_safe(self.prefill_w)
        self.prefill_w.plan(h(qo), h(kv_indptr), h(kv_idx), h(kv_last), self.m.hq, self.m.hkv, self.m.d, ps,
                            causal=True, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)
        p = t(pos)
        attn = lambda q, kc, vc: self.prefill_w.run(q, (kc, vc))  # noqa: E731
        assert T == qo[-1]
        tok = None
        if samp:
            last = t([qo[i + 1] - 1 for i in samp], torch.int64)
            logits = self.m.forward(ids_d, p, slots, last, attn)
            tok = self._sample(logits, t([chunks[i][0].row for i in samp], torch.int64))
        else:   # prompt chunks only, none complete: KV only (the last row's logits are computed and dropped)
            self.m.forward(ids_d, p, slots, t([T - 1], torch.int64), attn)
        if PROFILE:
            self._fine['eager'] += time.perf_counter() - _e
            self._fine['eager_share'] += 1e-3   # printed x1e3 per step: the share of steps
        return tok

    def _process(self, p: Pending) -> None:
        if PROFILE:
            _s = time.perf_counter()
            p.event.synchronize()
            self._fine['sync'] += time.perf_counter() - _s
        else:
            p.event.synchronize()
        toks = p.host.tolist()
        now = time.perf_counter()
        out, every = [], (self.emit_every if self.dispatch else 1)
        for s, tok in zip(p.seqs, toks):
            if s.finished:                 # EOS seen in an earlier step: this token was the wasted one
                continue
            if not s.out:
                s.t_first = now
            s.out.append(tok)
            self.n_tokens += 1
            fin = None
            if tok in self.eos:
                fin = 'stop'
            elif len(s.out) >= s.max_tokens:
                fin = 'length'
            if s.aborted:
                fin = fin or 'abort'
            if fin:
                s.finished = fin
                self._retire(s)
            if not s.aborted:
                if tok not in self.eos:
                    s.buf.append(self.text_of(tok))
                    c = self.code_of[tok]
                    if c >= 0:
                        s.cbuf.append(int(c))
                if fin or len(s.out) == 1 or len(s.buf) >= every:
                    out.append((s.sink, delta(''.join(s.buf), s.cbuf), fin))
                    s.buf.clear()
                    s.cbuf = []
        if out:
            self._emit(out)

    def _emit(self, out: list) -> None:
        """Hand (sink, text, finish) deliveries over: through dispatch as one callback, or directly."""
        if self.dispatch is None:
            for sink, text, fin in out:
                sink(text, fin)
        else:
            self.dispatch(lambda: [sink(text, fin) for sink, text, fin in out])

    def _sample(self, logits: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        """vLLM's sampler on the device; writes the tokens to cur_tok[rows] and marks penalty[rows, tok].
        Shapes only (no host sync, no data-dependent branch): it runs inside the decode graphs too."""
        l = logits.float()
        rep = self.rep_t.index_select(0, rows)[:, None]
        l = torch.where(self.penalty.index_select(0, rows), torch.where(l > 0, l / rep, l * rep), l)
        temp = self.temp_t.index_select(0, rows)
        greedy = temp < 1e-5
        probs = (l / torch.where(greedy, torch.ones_like(temp), temp)[:, None]).softmax(-1)
        tok = probs.div_(torch.empty_like(probs).exponential_()).argmax(-1)
        tok = torch.where(greedy, l.argmax(-1), tok)
        self.penalty.index_put_((rows, tok), self.true_)
        self.cur_tok.index_copy_(0, rows, tok)
        return tok

    # ------------------------------------------------------------------ CUDA graphs
    def _capture_prefill(self, tb: int, pool):
        """A graph that prefills ONE prompt of up to `tb` tokens and samples its first token. Inputs (one int64
        buffer): ids[tb], positions[tb], KV slots[tb], [last token index, row]; pad tokens write their KV to the
        trash page and attention reads only the real ones (the wrapper is planned per step with the real length).
        Checked: FlashInfer fa2 paged prefill replayed with a shorter real length matches eager (max 0.001)."""
        m, dev = self.m, self.device
        b_in = torch.zeros(3 * tb + 2, dtype=torch.int64, device=dev)
        b_in[3 * tb + 1] = self.scratch
        b_tok = torch.zeros(1, dtype=torch.int64, device=dev)
        bufs = (torch.zeros(2, dtype=torch.int32, device=dev), torch.zeros(2, dtype=torch.int32, device=dev),
                torch.zeros(self.max_pages_seq, dtype=torch.int32, device=dev), torch.ones(1, dtype=torch.int32, device=dev))
        w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            self.ws, 'NHD', use_cuda_graph=True, qo_indptr_buf=bufs[0], paged_kv_indptr_buf=bufs[1],
            paged_kv_indices_buf=bufs[2], paged_kv_last_page_len_buf=bufs[3], backend='fa2')
        self._plan_prefill(w, tb, tb, [0] * self.max_pages_seq)   # capture against the trash page

        def step():
            ids, pos, slots = b_in[:tb], b_in[tb:2 * tb], b_in[2 * tb:3 * tb]
            last, row = b_in[3 * tb:3 * tb + 1], b_in[3 * tb + 1:]
            logits = m.forward(ids, pos, slots, last, lambda q, kc, vc: w.run(q, (kc, vc)))
            b_tok.copy_(self._sample(logits, row))

        for _ in range(2):
            step()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool, stream=self.stream):
            step()
        self.penalty[self.scratch].zero_()
        return g, w, b_in, b_tok, bufs

    def _plan_prefill(self, w, T: int, kv_len: int, pages: list) -> None:
        """Plan a one-prompt prefill: T query tokens, the last of them at kv_len - 1."""
        ps = self.page_size
        npg = (kv_len + ps - 1) // ps
        h = lambda x: self.pin.host(x, torch.int32)  # noqa: E731
        self._plan_safe(w)
        w.plan(h([0, T]), h([0, npg]), h(pages[:npg]), h([kv_len - (npg - 1) * ps]), self.m.hq, self.m.hkv,
               self.m.d, ps, causal=True, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)

    def _plan_safe(self, w) -> None:
        """Before planning a FlashInfer wrapper again: plan() stages the schedule in a pinned host buffer and copies
        it to the device asynchronously, so planning while an earlier step of the same wrapper is still queued
        could rewrite that buffer under its copy. Wait for that step (normally long done)."""
        ev = self._wev.get(w)
        if ev is not None and not ev.query():
            ev.synchronize()
        self._used.append(w)

    def _prefill_graph(self, s, start: int, n: int):
        """One prompt (start..start+n, completing it) through the graph of its bucket. Returns its token [1]."""
        tb = min(b for b in self.prefill_buckets if b >= n)
        g, w, b_in, b_tok, _ = self.prefill_graphs[tb]
        ps = self.page_size
        a = np.zeros(3 * tb + 2, dtype=np.int64)
        a[:n] = s.prompt[start:start + n]
        a[tb:tb + n] = np.arange(start, start + n)
        p = np.arange(start, start + n)
        a[2 * tb:2 * tb + n] = np.asarray(s.pages, dtype=np.int64)[p // ps] * ps + p % ps   # pads: slot 0 (trash)
        a[3 * tb] = n - 1
        a[3 * tb + 1] = s.row
        b_in.copy_(self.pin.to(a, torch.int64, self.device))
        self._plan_prefill(w, n, start + n, s.pages)
        if PROFILE:
            _r = time.perf_counter()
        g.replay()
        if PROFILE:
            self._fine['prefill_graph'] += time.perf_counter() - _r
            self._fine['prefill_graph_share'] += 1e-3
        return b_tok

    def _capture(self) -> None:
        """One graph per bucket: rows/positions in -> tokens, block tables, KV slots, lengths (on the device) -> 28
        layers -> logits -> sampler. Every tensor a graph reads must outlive it (it holds raw pointers): they are
        kept in self.graphs."""
        m, ps, dev = self.m, self.page_size, self.device
        sizes = bucket_sizes(self.max_seqs)
        pool = torch.cuda.graph_pool_handle()
        for bs in sorted(sizes, reverse=True):          # largest first: smaller graphs reuse its pool
            b_in = torch.zeros(2, bs, dtype=torch.int64, device=dev)    # [rows; positions]
            b_in[0] = self.scratch
            last = torch.arange(bs, dtype=torch.int64, device=dev)
            b_tok = torch.zeros(bs, dtype=torch.int64, device=dev)

            def step():
                rows, pos = b_in[0], b_in[1]
                ids = self.cur_tok.index_select(0, rows)
                bt = self.block_table.index_select(0, rows)
                slots = bt.gather(1, (pos // ps)[:, None]).squeeze(1).long() * ps + pos % ps
                lens = (pos + 1).to(torch.int32)

                def attn(q, kc, vc):
                    return flashinfer.decode.trtllm_batch_decode_with_kv_cache(
                        q, (kc, vc), self.ws_decode, bt, lens, self.max_model_len, bmm1_scale=self.scale,
                        bmm2_scale=1.0, kv_layout='NHD')

                logits = m.forward(ids, pos, slots, last, attn)
                b_tok.copy_(self._sample(logits, rows))

            for _ in range(2):
                step()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool, stream=self.stream):
                step()
            self.graphs[bs] = (g, b_in, b_tok, last)
        for tb in sorted(self.prefill_buckets, reverse=True):
            self.prefill_graphs[tb] = self._capture_prefill(tb, pool)
        torch.cuda.synchronize()
        for n in range(1, self.max_seqs + 1):
            self._bucket_for[n] = min(b for b in sizes if b >= n)
