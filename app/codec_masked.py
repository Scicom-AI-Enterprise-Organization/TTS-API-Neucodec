"""NeuCodec's decoder over a padded batch, with every row decoded as if it were alone.

Why padding breaks the stock decoder (see `_batch_one` in app/main.py): the backbone's GroupNorms take their statistics
over the WHOLE time axis, its convolutions read across the end of the sequence, attention attends to every frame, and
the ISTFT's overlap-add envelope counts every frame. Pad tokens change all four, and the error reaches the middle of
the window (-1.3 dB SNR measured).

This forward masks each of them, row by row:
  - GroupNorm statistics over the row's own frames only;
  - every convolution's input zeroed past the row's end, which is exactly the zero padding the unpadded conv sees;
  - attention keys past the row's end masked out (the decoder's RoPE rotates by head index, not time, so a frame's
    position never enters);
  - spectra past the row's end zeroed before the ISTFT, and the window envelope built from the row's own frames.
Per-frame layers (linear, RMSNorm, LayerNorm, MLP) need nothing. So a row's samples up to len * hop are the unpadded
decode's, up to float rounding (the masked GroupNorm sums in another order than cuDNN's), and rows of ANY lengths batch
together: the codec runs a few wide batches instead of many one-row decodes. Nothing here changes weights or layers;
`bench/codec_masked_test.py` compares it with the stock decode at every length it serves.
"""
import torch
import torch.nn.functional as F
from einops import rearrange


def _gn(gn: torch.nn.GroupNorm, x: torch.Tensor, m: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """GroupNorm of x [B, C, T] over the frames where m [B, 1, T] is 1; n [B] = frames per row."""
    B, C, T = x.shape
    G = gn.num_groups
    xg = x.float().view(B, G, C // G, T)
    mg = m.view(B, 1, 1, T)
    cnt = (n * (C // G)).view(B, 1, 1, 1)
    mean = (xg * mg).sum((2, 3), keepdim=True) / cnt
    d = (xg - mean) * mg
    var = (d * d).sum((2, 3), keepdim=True) / cnt
    y = ((xg - mean) * torch.rsqrt(var + gn.eps)).view(B, C, T)
    return (y * gn.weight.view(1, C, 1) + gn.bias.view(1, C, 1)).to(x.dtype)


def _resnet(blk, x: torch.Tensor, m: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    h = _gn(blk.norm1, x, m, n)
    h = blk.conv1(F.silu(h) * m)
    h = _gn(blk.norm2, h, m, n)
    h = blk.conv2(F.silu(h) * m)       # dropout: eval
    return x + h


def _transformer(blk, x: torch.Tensor, kmask: torch.Tensor) -> torch.Tensor:
    att = blk.att
    q, k, v = rearrange(att.c_attn(blk.att_norm(x)), "b t (r h d) -> r b h t d", r=3, h=att.n_heads)
    q, k = att.rotary_embed(q), att.rotary_embed(k)
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=kmask, dropout_p=0.0, is_causal=False)
    x = x + att.c_proj(rearrange(y, "b h t d -> b t (h d)"))
    return x + blk.mlp(blk.ffn_norm(x))


def _istft(ist, spec: torch.Tensor, fm: torch.Tensor) -> torch.Tensor:
    """ISTFT 'same' of spec [B, N, T] with frames past each row's end (fm [B, T] = 0) left out."""
    pad = (ist.win_length - ist.hop_length) // 2
    B, N, T = spec.shape
    ifft = torch.fft.irfft(spec * fm[:, None, :], ist.n_fft, dim=1, norm="backward")
    ifft = ifft * ist.window[None, :, None]
    L = (T - 1) * ist.hop_length + ist.win_length
    fold = dict(output_size=(1, L), kernel_size=(1, ist.win_length), stride=(1, ist.hop_length))
    y = F.fold(ifft, **fold)[:, 0, 0, pad:-pad]
    wsq = ist.window.square()[None, :, None] * fm[:, None, :]          # [B, win, T]
    env = F.fold(wsq, **fold)[:, 0, 0, pad:-pad]
    return y / torch.where(env > 1e-11, env, torch.ones_like(env))     # past the end: 0 / 1, sliced off anyway


@torch.no_grad()
def decode_masked(codec, codes: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
    """codes [B, T] (anything past lens[b] is ignored), lens [B] -> audio [B, 1, T * hop]; row b is valid up to
    lens[b] * hop samples."""
    B, T = codes.shape
    fm = (torch.arange(T, device=codes.device)[None, :] < lens[:, None]).to(torch.float32)   # [B, T]
    m = fm[:, None, :]                                                                        # [B, 1, T]
    n = lens.to(torch.float32)
    kmask = fm.bool()[:, None, None, :]                                                       # [B, 1, 1, T]

    emb = codec.generator.quantizer.get_output_from_indices(codes[:, :, None])               # [B, T, D]
    x = codec.fc_post_a(emb)                                                                  # [B, T, C]
    bb = codec.generator.backbone
    x = bb.embed(x.transpose(1, 2) * m)                                                       # [B, C, T]
    for blk in bb.prior_net:
        x = _resnet(blk, x, m, n)
    x = x.transpose(1, 2)
    for blk in bb.transformers:
        x = _transformer(blk, x, kmask)
    x = x.transpose(1, 2)
    for blk in bb.post_net:
        x = _resnet(blk, x, m, n)
    x = bb.final_layer_norm(x.transpose(1, 2))

    head = codec.generator.head
    xp = head.out(x).transpose(1, 2)
    mag, p = xp.chunk(2, dim=1)
    mag = torch.clip(torch.exp(mag), max=1e2)
    S = mag * (torch.cos(p) + 1j * torch.sin(p))
    return _istft(head.istft, S, fm).unsqueeze(1)
