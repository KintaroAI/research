"""Task 00471. Spatial scaling of vm446's 180 unmodified clean Wan sequences."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from priming_audit import require
import wanboard as wan
from wancursor import WARM

BATCH = {128: 4, 256: 1}
ALL_BATCH = {64: 4, 128: 4, 192: 1, 256: 1}
COUNT = 180


def read(parent):
    with np.load(wan.check(parent/'Warm.npz', WARM), allow_pickle=False) as z:
        np.testing.assert_array_equal(z['source'], z['target'], strict=True)
        clips = np.concatenate((z['anchor'][:, None], z['target']), axis=1)
    require(clips.shape == (COUNT, 33, 64, 64) and clips.dtype == np.uint8, 'Original Wan clips')
    return clips


def enlarge(frames, size):
    require(size in ALL_BATCH and frames.shape[1:] == (33, 64, 64) and frames.dtype == np.uint8,
            'Expected a 64-pixel source and one anchor per film')
    scale = size//64
    return frames.repeat(scale, axis=2).repeat(scale, axis=3)


def batches(size, replay):
    b = ALL_BATCH[size]
    require(COUNT % b == 0, 'Expected full batches')
    offsets = (0, COUNT-b) if replay else range(0, COUNT, b)
    return [slice(i, i+b) for i in offsets]


def digest(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def reconstruct(model, expanded):
    frames = torch.from_numpy(expanded).cuda()
    x = wan.video(frames[:, 0], frames[:, 1:])
    z = model.encode(x).latent_dist.mode()
    require(z.shape == (len(x), 16, 9, x.size(3)//8, x.size(4)//8), 'Latent shape')
    raw = model.decode(z).sample
    require(x.shape == raw.shape and torch.isfinite(z).all() and torch.isfinite(raw).all(),
            'Invalid Wan video')
    return wan.grayscale(raw).cpu().numpy(), list(z.shape[1:])


def run_size(out, clips, model, size, replay):
    path = out/f'native_{size}.npy'
    record = out/f'run_{size}.json'
    temp = out/f'working_{size}.npy'
    shape = (COUNT, 32, size, size)
    if replay:
        saved = json.loads(record.read_text())
        require(saved['sha256'] == digest(path), 'Native output hash')
        pixels = np.load(path, mmap_mode='r', allow_pickle=False)
        require(pixels.shape == shape and pixels.dtype == np.uint8, 'Output shape or type')
    else:
        require(not path.exists() and not record.exists(), 'Use a fresh output folder')
        pixels = np.lib.format.open_memmap(temp, mode='w+', dtype=np.uint8, shape=shape)
    input_hash = hashlib.sha256()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for take in batches(size, replay):
        expanded = enlarge(clips[take], size)
        input_hash.update(expanded)
        y, latent = reconstruct(model, expanded)
        if replay:
            np.testing.assert_array_equal(y, pixels[take], strict=True)
            require(saved['latent_shape'] == latent and saved['batch'] == ALL_BATCH[size], 'Replay settings')
            print('Matched', size, 'sequences', take.start+1, 'to', take.stop, 'all 32 frames', flush=True)
        else:
            pixels[take] = y
            if take.start == 0 or take.stop % 4 == 0:
                print(size, take.stop, 'sequences in', round(time.monotonic()-start, 1), 'seconds',
                      'peak MiB', torch.cuda.max_memory_allocated()//1048576, 'latent', latent, flush=True)
    if replay:
        return
    pixels.flush()
    del pixels
    temp.rename(path)
    info = dict(batch=ALL_BATCH[size], size=size, count=COUNT, latent_shape=latent, sha256=digest(path),
                inputs=input_hash.hexdigest(), seconds=time.monotonic()-start,
                peak_bytes=torch.cuda.max_memory_allocated())
    record.write_text(json.dumps(info, indent=2)+'\n')


@torch.inference_mode()
def infer(out, clips, weights, sides, source_hash, replay=False):
    import diffusers
    from diffusers import AutoencoderKLWan
    wan.files(weights)
    require(clips.shape == (COUNT, 33, 64, 64) and clips.dtype == np.uint8, "Unexpected input films")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    out.mkdir(exist_ok=True, parents=True)
    model = AutoencoderKLWan.from_pretrained(weights, local_files_only=True, use_safetensors=True,
                                             low_cpu_mem_usage=False).eval().requires_grad_(False).cuda()
    require(not model.training and not any(p.requires_grad for p in model.parameters())
            and all(p.dtype == torch.float32 for p in model.parameters()), 'Expected frozen float32 Wan')
    info = dict(revision=wan.REVISION, files=wan.FILES, warm=source_hash, diffusers=diffusers.__version__,
                torch=str(torch.__version__), cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
                params=sum(p.numel() for p in model.parameters()), precision='float32',
                sampling='posterior mean', scaling='integer pixel replication')
    print(info, flush=True)
    config = out/'run.json'
    if replay or config.exists():
        saved = json.loads(config.read_text())
        for k in ('revision','files','warm','params','precision','scaling','sampling'):
            require(info[k] == saved[k], 'Changed '+k)
    else:
        config.write_text(json.dumps(info, indent=2)+'\n')
    for side in sides:
        run_size(out, clips, model, side, replay)


def run(out, parent, weights, replay=False, size=None):
    infer(out, read(parent), weights, BATCH if size is None else [size], WARM, replay)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('out', 'parent', 'weights'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--replay', action='store_true')
    parser.add_argument('--size', type=int, choices=ALL_BATCH)
    run(**vars(parser.parse_args()))
