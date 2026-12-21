"""Qwen3 causal LM (the TTS speech-token model) on torch + FlashInfer: no vLLM.

Kernels: cuBLAS bf16 GEMMs (QKV and gate/up merged), FlashInfer paged attention (the caller passes `attn`, a
prefill wrapper's run or trtllm-gen decode, the same for every layer), one Triton kernel for q/k RMSNorm + RoPE + the
KV-cache write (app/lm_native/kernels.py), FlashInfer add+RMSNorm and SiLU*mul.

KV cache: one tensor [L, 2, pages, page_size, kv_heads, head_dim] (FlashInfer's NHD layout per layer). A step's new
keys and values are written at `slots` (page * page_size + offset) before attention, so the attention of every row
sees its own new token(s) and everything before them.

Per layer a decode step is 8 kernels (+ cuBLAS split-K reductions): QKV GEMM, norm+RoPE+KV write, attention,
o_proj, add+norm, gate/up GEMM, SiLU*mul, down GEMM.

Only the rows in `last` (the last token of each sequence in the step) go through the last layer's o_proj / MLP, the
final norm and the LM head: one logits row per sequence.
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass

import flashinfer
import torch
import torch.nn.functional as F
from safetensors import safe_open

from app.lm_native.kernels import qk_norm_rope_cache


@dataclass
class Layer:
    in_norm: torch.Tensor
    post_norm: torch.Tensor
    q_norm: torch.Tensor
    k_norm: torch.Tensor
    wqkv: torch.Tensor
    wo: torch.Tensor
    wgu: torch.Tensor
    wdown: torch.Tensor


class Qwen3:
    def __init__(self, path: str, device: torch.device, dtype=torch.bfloat16):
        cfg = json.load(open(os.path.join(path, 'config.json')))
        assert cfg.get('model_type') == 'qwen3', cfg.get('model_type')
        assert not cfg.get('rope_scaling'), 'rope_scaling is not implemented'
        self.cfg, self.device, self.dtype = cfg, device, dtype
        self.H, self.L = cfg['hidden_size'], cfg['num_hidden_layers']
        self.hq, self.hkv = cfg['num_attention_heads'], cfg['num_key_value_heads']
        self.d = cfg.get('head_dim') or self.H // self.hq
        self.inter = cfg['intermediate_size']
        self.eps = cfg['rms_norm_eps']
        self.vocab = cfg['vocab_size']
        self.max_pos = cfg['max_position_embeddings']

        raw: dict[str, torch.Tensor] = {}
        for f in sorted(glob.glob(os.path.join(path, '*.safetensors'))):
            with safe_open(f, 'pt', device=str(device)) as sf:
                for k in sf.keys():
                    raw[k[len('model.'):] if k.startswith('model.') else k] = sf.get_tensor(k).to(dtype)
        d = self.d
        self.embed = raw.pop('embed_tokens.weight')
        self.final_norm = raw.pop('norm.weight')
        lm = raw.pop('lm_head.weight', None)
        self.lm_head = self.embed if lm is None else lm  # tied in the TTS checkpoints
        self.layers: list[Layer] = []
        for i in range(self.L):
            g = lambda n: raw.pop(f'layers.{i}.{n}')  # noqa: E731
            self.layers.append(Layer(
                in_norm=g('input_layernorm.weight'), post_norm=g('post_attention_layernorm.weight'),
                q_norm=g('self_attn.q_norm.weight'), k_norm=g('self_attn.k_norm.weight'),
                wqkv=torch.cat([g('self_attn.q_proj.weight'), g('self_attn.k_proj.weight'),
                                g('self_attn.v_proj.weight')], 0).contiguous(),
                wo=g('self_attn.o_proj.weight').contiguous(),
                wgu=torch.cat([g('mlp.gate_proj.weight'), g('mlp.up_proj.weight')], 0).contiguous(),
                wdown=g('mlp.down_proj.weight').contiguous()))
        assert not raw, f'unused weights: {list(raw)[:5]}'
        torch.cuda.empty_cache()

        theta = cfg.get('rope_theta', 1e6)
        inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
        fr = torch.outer(torch.arange(self.max_pos, dtype=torch.float, device=device), inv)
        self.cos_sin = torch.cat([fr.cos(), fr.sin()], -1).contiguous()  # float32 [max_pos, d], NeoX layout
        self.kv: torch.Tensor | None = None

    def alloc_kv(self, pages: int, page_size: int) -> None:
        self.page_size = page_size
        self.kv = torch.zeros(self.L, 2, pages, page_size, self.hkv, self.d, dtype=self.dtype, device=self.device)

    @torch.inference_mode()
    def forward(self, ids: torch.Tensor, pos: torch.Tensor, slots: torch.Tensor, last: torch.Tensor,
                attn, out: torch.Tensor | None = None) -> torch.Tensor:
        """ids int [T], pos / slots int [T], last int64 [B], attn(q [T, hq, d], k_cache, v_cache) -> [T, hq, d].
        Returns bf16 logits [B, vocab] (written into `out` when given: CUDA-graph safe, fixed shapes)."""
        T = ids.shape[0]
        hq, hkv, d, eps = self.hq, self.hkv, self.d, self.eps
        qs = hq * d
        x = F.embedding(ids, self.embed)
        residual = x.clone()
        h = flashinfer.norm.rmsnorm(x, self.layers[0].in_norm, eps)
        for i, ly in enumerate(self.layers):
            if i > 0:
                flashinfer.norm.fused_add_rmsnorm(x, residual, ly.in_norm, eps)  # x <- norm(x + res), res <- x + res
                h = x
            kc, vc = self.kv[i, 0], self.kv[i, 1]
            q = torch.empty(T, hq, d, dtype=self.dtype, device=self.device)
            qk_norm_rope_cache(F.linear(h, ly.wqkv), q, kc, vc, ly.q_norm, ly.k_norm, self.cos_sin, pos, slots,
                               hq, hkv, d, eps)
            a = attn(q, kc, vc).view(T, qs)
            if i == self.L - 1:
                a = a.index_select(0, last)
                residual = residual.index_select(0, last)
            x = F.linear(a, ly.wo)
            flashinfer.norm.fused_add_rmsnorm(x, residual, ly.post_norm, eps)
            x = F.linear(flashinfer.activation.silu_and_mul(F.linear(x, ly.wgu)), ly.wdown)
        flashinfer.norm.fused_add_rmsnorm(x, residual, self.final_norm, eps)
        if out is None:
            return F.linear(x, self.lm_head)
        torch.mm(x, self.lm_head.t(), out=out)
        return out
