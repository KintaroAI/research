"""Task 00470. Reconstruct the same vm446 films with a larger, thicker cursor."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from priming_audit import require
from stream_live import save
import wanboard as wan


WARM = '9944fba5b8f7c994240c07cda77415473e2e5fe7e728200ff2c6da001c1b2c8c'


def enlarge(original):
    """Grow the original plus into the gutters. Keep the goal visible above it."""
    copy = original.copy()
    frames = copy.reshape(-1, 64, 64)
    centers = frames[:, 20::8, 12:53:8] == 168
    require((centers.sum((1, 2)) == 1).all(), 'Expected one source cursor')
    i, row, col = centers.nonzero()
    y, x = 20+8*row, 12+8*col
    for dy in range(-4, 5):
        for dx in range(-4, 5):
            if min(abs(dx), abs(dy)) > 1:
                continue
            inside = y+dy < 64
            frames[i[inside], y[inside]+dy, x[inside]+dx] = 168
    copy[original == 246] = 246
    return copy


def sources(parent):
    with np.load(wan.check(parent/'Warm.npz', WARM), allow_pickle=False) as z:
        data = dict(original=z['target'], anchor=z['anchor'], actions=z['actions'], small=z['Wan'])
        np.testing.assert_array_equal(z['source'], data['original'], strict=True)
    data['big_anchor'] = enlarge(data['anchor'])
    data['enlarged'] = enlarge(data['original'])
    return data


@torch.inference_mode()
def run(out, parent, weights, replay=False):
    import diffusers
    from diffusers import AutoencoderKLWan
    wan.files(weights)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    out.mkdir(exist_ok=True, parents=True)
    data = sources(parent)
    model = AutoencoderKLWan.from_pretrained(weights, local_files_only=True, use_safetensors=True,
                                             low_cpu_mem_usage=False).eval().requires_grad_(False).cuda()
    require(not model.training and not any(p.requires_grad for p in model.parameters()), 'Unfrozen VAE')
    info = dict(revision=wan.REVISION, files=wan.FILES, warm=WARM, batch=wan.BATCH, stroke=3,
                span=9, intensity=168, ring_on_top=True, diffusers=diffusers.__version__,
                torch=str(torch.__version__), cuda=torch.version.cuda, device=torch.cuda.get_device_name())
    print(info, flush=True)
    inputs = wan.video(torch.from_numpy(data['big_anchor']).cuda(), torch.from_numpy(data['enlarged']).cuda())
    if replay:
        with np.load(out/'Warm.npz', allow_pickle=False) as z:
            for key, value in data.items():
                np.testing.assert_array_equal(value, z[key], strict=True)
            data['large'] = z['large']
        old = json.loads((out/'run.json').read_text())
        for key in ('revision','files','warm','batch','stroke','span','intensity','ring_on_top'):
            require(info[key] == old[key], 'Changed experiment')
        for name, anchor, source in (('small','anchor','original'), ('large','big_anchor','enlarged')):
            for batch in (slice(0, 8), slice(176, 180)):
                x = wan.video(torch.from_numpy(data[anchor][batch]).cuda(),
                              torch.from_numpy(data[source][batch]).cuda())
                y = wan.forward('Wan', model, x)[0]
                np.testing.assert_array_equal(y.cpu().numpy(), data[name][batch], strict=True)
            print('Matched all 32 frames for 12 sequences', name, flush=True)
        return
    outputs = []
    for i, batch in enumerate(inputs.split(wan.BATCH)):
        y, _, _ = wan.timed('Wan', model, batch)
        outputs.append(y.cpu().numpy())
        print('Reconstructed', i*wan.BATCH+len(batch), flush=True)
    data['large'] = np.concatenate(outputs)
    require(data['large'].shape == (180, 32, 64, 64), 'Missing sequences')
    save(out/'Warm.npz', data)
    (out/'run.json').write_text(json.dumps(info, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('out', 'parent', 'weights'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--replay', action='store_true')
    run(**vars(parser.parse_args()))
