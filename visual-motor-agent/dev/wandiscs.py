"""Task 00473. Four open Discs recordings through frozen Wan, one film at a time."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

import cross_discs as discs
from priming_audit import require
from stream_live import save
import wanboard
from wanscale import digest, enlarge, reconstruct


SIZES = (64, 128, 192, 256)
PER = 45


def indices():
    local = ((2*np.arange(PER, dtype=np.int64)+1)*discs.PER_RECORDING)//(2*PER)
    return np.concatenate([local + k*discs.PER_RECORDING for k in range(len(discs.OPEN))])


def source():
    ids = indices()
    films = np.empty((len(ids), 33, 64, 64), np.uint8)
    for k, seed in enumerate(discs.OPEN):
        exam, episodes, starts = discs._recording(seed)
        rows = slice(PER*k, PER*(k+1))
        offsets = ids[rows] % discs.PER_RECORDING
        films[rows] = exam.frames[episodes[offsets, None], starts[offsets, None]+np.arange(-24, 9)]
    return dict(indices=ids, frames=films)


def process_mib():
    """Single snapshot while the model is loaded. Include the driver and allocator cache."""
    try:
        rows = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
                                        '--format=csv,noheader,nounits'], text=True, timeout=10)
        for line in rows.splitlines():
            pid, amount = line.split(',')
            if int(pid) == os.getpid():
                return int(amount)
    except (ValueError, OSError, subprocess.SubprocessError):
        pass
    return None


def read(out):
    with np.load(out/'source.npz', allow_pickle=False) as z:
        clips = z['frames']
        np.testing.assert_array_equal(z['indices'], indices(), strict=True)
    require(clips.shape == (180, 33, 64, 64) and clips.dtype == np.uint8, 'Expected 180 Discs films')
    return clips


def settings(out, model, films):
    import diffusers
    weights = list(model.parameters())
    require(not model.training and all(not p.requires_grad and p.dtype == torch.float32
                                       for p in weights), 'Expected frozen float32 VAE')
    info = dict(revision=wanboard.REVISION, files=wanboard.FILES, warm=hashlib.sha256(films).hexdigest(),
                indices=hashlib.sha256(indices()).hexdigest(), precision='float32', sampling='posterior mean',
                scaling='integer pixel replication', diffusers=diffusers.__version__, torch=str(torch.__version__),
                cuda=torch.version.cuda, device=torch.cuda.get_device_name(), params=sum(p.numel() for p in weights))
    config = out/'run.json'
    if config.exists():
        old = json.loads(config.read_text())
        for key in ('revision', 'files', 'warm', 'indices', 'params', 'precision', 'scaling', 'sampling'):
            require(old[key] == info[key], 'Inconsistent '+key)
    else:
        config.write_text(json.dumps(info, indent=2)+'\n')
    return sum(p.numel()*p.element_size() for p in weights)


@torch.inference_mode()
def run(out, weights, size, replay):
    from diffusers import AutoencoderKLWan
    wanboard.files(weights)
    films = read(out)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoencoderKLWan.from_pretrained(weights, local_files_only=True, use_safetensors=True,
                                             low_cpu_mem_usage=False).eval().requires_grad_(False).cuda()
    weight_bytes = settings(out, model, films)
    path, record = out/f'native_{size}.npy', out/f'run_{size}.json'
    shape = (len(films), 32, size, size)
    if replay:
        info = json.loads(record.read_text())
        require(info['sha256'] == digest(path) and info['batch'] == 1, 'Changed native data')
        pixels = np.load(path, mmap_mode='r', allow_pickle=False)
        require(pixels.shape == shape and pixels.dtype == np.uint8, 'Invalid native output')
        rows = (0, len(films)-1)
    else:
        require(not path.exists() and not record.exists(), 'Use a fresh output folder')
        temp = out/f'working_{size}.npy'
        pixels = np.lib.format.open_memmap(temp, mode='w+', dtype=np.uint8, shape=shape)
        rows = range(len(films))
    torch.cuda.reset_peak_memory_stats()
    inputs = hashlib.sha256()
    start = time.monotonic()
    for j in rows:
        expanded = enlarge(films[j:j+1], size)
        inputs.update(expanded)
        y, latent = reconstruct(model, expanded)
        if replay:
            np.testing.assert_array_equal(y[0], pixels[j], strict=True)
            require(latent == info['latent_shape'], 'Wrong replay dimensions')
            print('Matched', size, 'sequence', j+1, 'all 32 frames', flush=True)
        else:
            pixels[j] = y[0]
            if j == 0 or (j+1) % 10 == 0:
                print(size, j+1, 'clips in', round(time.monotonic()-start, 1),
                      'seconds, peak allocated/reserved MiB', torch.cuda.max_memory_allocated()//1048576,
                      torch.cuda.max_memory_reserved()//1048576, flush=True)
    if replay:
        return
    elapsed = time.monotonic()-start
    snapshot = process_mib()
    pixels.flush()
    del pixels
    temp.rename(path)
    info = dict(size=size, batch=1, count=len(films), latent_shape=latent, seconds=elapsed,
                sha256=digest(path), inputs=inputs.hexdigest(), weights_bytes=weight_bytes,
                peak_bytes=torch.cuda.max_memory_allocated(), reserved_bytes=torch.cuda.max_memory_reserved(),
                process_mib=snapshot)
    record.write_text(json.dumps(info, indent=2)+'\n')
    print(size, 'process MiB', snapshot, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--size', type=int, choices=SIZES)
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    if args.size is None:
        require(not args.replay and args.weights is None, 'Supply a size for reconstruction')
        args.out.mkdir(exist_ok=True, parents=True)
        data = source()
        save(args.out/'source.npz', data)
        print('180 open Discs sequences with the preceding anchor', hashlib.sha256(data['frames']).hexdigest())
    else:
        require(args.weights is not None, 'Expected Wan checkpoint')
        run(**vars(args))
