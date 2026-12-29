"""One-time F178 capture. The standalone replay modules never import this file."""
from pathlib import Path
import sys

import numpy as np
import torch

import search_routes as base
from crossed_graph import digest, write

SPEC = base.HERE.parent/'tasks/00166-attention-replay.json'


def raw(model, tokens):
    heads = list(base.dense_heads(model, tokens))
    qkv = torch.stack([torch.stack((q, k, v), dim=-2) for q, k, v, _ in heads])
    y = torch.stack([answer for *_, answer in heads])
    return qkv, y


@torch.inference_mode()
def main(out, cache, archive):
    if '4090' not in torch.cuda.get_device_name() or torch.get_float32_matmul_precision() != 'highest':
        raise ValueError('study capture uses RTX 4090, FP32, TF32 off')
    assert base.load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    folder = out/'pack'
    folder.mkdir(exist_ok=True, parents=True)
    cases = {}
    for split, row in [('validation', 0), ('report', 32)]:
        text = base.inputs(cache, archive, split)[row*8192:(row+1)*8192]
        tokens = torch.as_tensor(text, device='cuda')
        for seed in base.WEIGHTS:
            name = f'{split}-{seed}'
            model = base.frozen(archive, seed)
            qkv, y = raw(model, tokens)
            end = 4112
            edited = tokens.clone()
            edited[end:] = (tokens[end:].long()+97) % 256
            q2, y2 = raw(model, edited)
            error = max(float((a[:, :, :end]-b[:, :, :end]).abs().max())
                        for a, b in [(qkv, q2), (y, y2)])
            assert error <= 1e-4 and (qkv[:, :, end:]-q2[:, :, end:]).abs().max() > .01
            files = {}
            for label, value in [('qkv', qkv.cpu().numpy()), ('outputs', y.cpu().numpy()), ('text', text)]:
                path = folder/f'{name}-{label}.npy'
                assert np.isfinite(value).all()
                np.save(path, value, allow_pickle=False)
                files[label] = dict(sha256=digest(path), shape=list(value.shape), dtype=str(value.dtype))
            cases[name] = dict(seed=seed, split=split, stream_sha=base.STREAM[split], row=row,
                               weights=base.WEIGHTS[seed], files=files, future_error=error)
            print(name, 'native prefix difference', error)
    write(folder/'manifest.json', dict(version=1, model='F157 Dense with F151 normalized Q and K',
          device=torch.cuda.get_device_name(), torch=str(torch.__version__), cases=cases,
          spec_sha256=digest(SPEC), source=base.sources('attention_capture', 'search_routes',
          'story_normalized', 'crossed', 'check_story_depth')))


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
