"""NeuCodec's decoder taken apart, so that its backbone can be trained and the rest stays as released.

    code [F] -- codebook (FSQ) -- fc_post_a -- e [F, 1024]
             -- BACKBONE (conv, 2 resnet blocks, 12 transformer blocks, 2 resnet blocks, layer norm) -- h [F, 1024]
             -- OUT (linear) -> log-magnitude [961, F] and phase [961, F] -- inverse STFT (1920 / 480) -- 24 kHz

Only BACKBONE and OUT are trained. The encoder, the codebook, `fc_post_a` and the inverse STFT are the released ones, so
a trained decoder reads the codes the language model already writes. A saved decoder is the folder
`app/tiny_decoder.py` loads (`config.json` + `model.safetensors`), i.e. `CODEC_DECODER=<folder>` serves it.
"""
import copy
import json
import os

import torch
import torch.nn as nn

SR, HOP = 24_000, 480
LOG_MAG_MAX = 4.6051702     # the head clips magnitudes at 1e2


def load_codec(device='cuda'):
    """The vendored NeuCodec (app/neucodec), frozen."""
    from app.neucodec import NeuCodec
    codec = NeuCodec.from_pretrained('neuphonic/neucodec').eval().requires_grad_(False).to(device)
    assert codec.sample_rate == SR
    return codec


class Frozen:
    """The pieces around the backbone, and the released decoder itself as the reference."""

    def __init__(self, codec):
        self.codec = codec
        self.g = codec.generator

    def emb(self, codes):
        """[B, F] codes -> [B, F, 1024], what the backbone reads."""
        return self.codec.fc_post_a(self.g.quantizer.get_output_from_indices(codes.unsqueeze(-1)))

    def wave(self, lm, p):
        """log-magnitude and phase, each [B, 961, F] -> [B, T]."""
        return self.g.head.istft(torch.exp(lm) * torch.complex(torch.cos(p), torch.sin(p)))

    @torch.no_grad()
    def released(self, codes):
        """[B, F] codes of ONE length -> [B, T], what the released decoder writes. Never pad a batch."""
        return self.codec.decode_code(codes.unsqueeze(1))[:, 0]


class Decoder(nn.Module):
    """The trainable part: a copy of the released backbone and output layer, dropout off (training = inference)."""

    def __init__(self, codec):
        super().__init__()
        self.backbone = copy.deepcopy(codec.generator.backbone)
        self.out = copy.deepcopy(codec.generator.head.out)
        for m in self.modules():
            if isinstance(m, nn.Dropout):
                m.p = 0.0
        self.requires_grad_(True)

    def forward(self, e):
        """[B, F, 1024] -> log-magnitude and phase, each [B, 961, F]."""
        lm, p = self.out(self.backbone(e)).transpose(1, 2).chunk(2, dim=1)
        return lm.clamp(max=LOG_MAG_MAX), p


class Encoder(nn.Module):
    """The trainable part of the encoder: the acoustic branch, the semantic adapter and the layer that mixes them.
    w2v-BERT, the codebook (FSQ and its projections) and `fc_post_a` stay as released, so a code keeps its place in
    the decoder's input space; what moves is which code a sound is given."""

    def __init__(self, codec):
        super().__init__()
        from app.neucodec.codec_encoder import CodecEncoder
        from app.neucodec.module import SemanticEncoder
        # built fresh and loaded, not deep-copied: the acoustic branch uses weight norm, which deepcopy refuses
        self.CodecEnc = CodecEncoder()
        self.SemanticEncoder_module = SemanticEncoder(1024, 1024, 1024)
        self.fc_prior = nn.Linear(2048, 2048)
        for name in ('CodecEnc', 'SemanticEncoder_module', 'fc_prior'):
            getattr(self, name).load_state_dict(getattr(codec, name).state_dict())
        self.requires_grad_(True)

    def forward(self, codec, y16, fb):
        """16 kHz audio [B, T] and w2v-BERT input features [B, F, 160] -> the latent the quantizer reads, [B, F', 2048]."""
        ac = self.CodecEnc(y16.unsqueeze(1)).transpose(1, 2)
        with torch.no_grad():
            sem = codec.semantic_model(fb).hidden_states[16].transpose(1, 2)
        sem = self.SemanticEncoder_module(sem)
        k = min(ac.shape[-1], sem.shape[-1])
        return self.fc_prior(torch.cat([sem[:, :, :k], ac[:, :, :k]], dim=1).transpose(1, 2))


def quantize(codec, z):
    """Latent [B, F, 2048] -> (quantized [B, F, 2048] with a straight-through gradient, codes [B, F])."""
    q, codes = codec.generator.quantizer(z)
    return q, codes[..., 0]


def load_encoder_into(codec, checkpoint):
    """Put a trained encoder (the `enc` state of a training checkpoint) into a loaded NeuCodec, in place."""
    sd = torch.load(checkpoint, map_location='cpu', weights_only=True)['enc']
    for name in ('CodecEnc', 'SemanticEncoder_module', 'fc_prior'):
        getattr(codec, name).load_state_dict({k[len(name) + 1:]: v for k, v in sd.items() if k.startswith(name + '.')})
    return codec


def save_decoder(dec, folder, meta=None):
    """Write `folder/config.json` and `folder/model.safetensors` in app/tiny_decoder.py's layout."""
    from safetensors.torch import save_file
    os.makedirs(folder, exist_ok=True)
    sd = {'backbone.' + k: v.detach().cpu().contiguous() for k, v in dec.backbone.state_dict().items()}
    sd.update({'out.' + k: v.detach().cpu().contiguous() for k, v in dec.out.state_dict().items()})
    save_file(sd, os.path.join(folder, 'model.safetensors'))
    json.dump({'arch': 'neucodec', 'sample_rate': SR, **(meta or {})}, open(os.path.join(folder, 'config.json'), 'w'), indent=1)


def load_decoder_into(codec, what):
    """`what`: 'released' (nothing to do), a decoder folder, or a training checkpoint (.pt). Returns the codec."""
    if what in ('', 'released', 'stock'):
        return codec
    if what.endswith('.pt'):
        ck = torch.load(what, map_location='cpu', weights_only=True)
        sd = ck['state']
        codec.generator.backbone.load_state_dict({k[len('backbone.'):]: v for k, v in sd.items() if k.startswith('backbone.')})
        codec.generator.head.out.load_state_dict({k[len('out.'):]: v for k, v in sd.items() if k.startswith('out.')})
        for m in codec.generator.backbone.modules():
            if isinstance(m, nn.Dropout):
                m.p = 0.0
        return codec
    from app.tiny_decoder import load_decoder
    return load_decoder(codec, what)
