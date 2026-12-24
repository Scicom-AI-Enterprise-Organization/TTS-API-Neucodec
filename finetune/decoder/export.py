"""A training checkpoint -> the folder the server loads.

    python -m finetune.decoder.export /runs/voice-gan/s10000.pt /models/decoder-voice --note "one voice, 10k steps"
    CODEC_DECODER=/models/decoder-voice uvicorn app.main:app ...        # app/tiny_decoder.py reads config.json + model.safetensors

The file holds the backbone and the output layer only (about 185M parameters); everything else is NeuCodec's own.
"""
import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('checkpoint')
    ap.add_argument('folder')
    ap.add_argument('--note', default='')
    a = ap.parse_args()
    import torch
    from .parts import Decoder, load_codec, load_decoder_into, save_decoder
    codec = load_decoder_into(load_codec('cpu'), a.checkpoint)
    step = torch.load(a.checkpoint, map_location='cpu', weights_only=True).get('step')
    save_decoder(Decoder(codec), a.folder, {'step': step, 'note': a.note})
    # read it back the way the server does and compare one decode
    from app.tiny_decoder import load_decoder
    back = load_decoder(load_codec('cpu'), a.folder)
    codes = torch.randint(0, 65536, (1, 1, 100))
    with torch.no_grad():
        d = float((codec.decode_code(codes) - back.decode_code(codes)).abs().max())
    assert d < 1e-5, d
    print('EXPORTED', a.folder, 'step', step, 'max difference reading it back', d)


if __name__ == '__main__':
    main()
