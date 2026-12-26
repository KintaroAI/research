"""Task 467. Audit real game transitions, visibility, label boundaries and Adam updates."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import eight
import eight_verify as check
import mazecursor as maze
from pairadapt_verify import events, film_hash
from pair_stream import generate, render
import paired_train as train
from priming_audit import require
from ratecontrol_check import exact


def readout(explore, hit):
    """Independently find the first forbidden frame at or after each prediction origin."""
    n = len(hit)
    bad = np.sort(np.r_[np.flatnonzero(explore)*2, np.flatnonzero(hit)*2+1, 2*n])
    origins = np.arange(24, 2*n-8).reshape(-1, 2)
    extent = bad[np.searchsorted(bad, origins)]-origins
    return np.arange(8) < extent[..., None]


def check_windows(data, folder):
    flags = readout(data['explore'], data['hit'])
    with np.load(folder/'masks.npz', allow_pickle=False) as z:
        exact(flags, z['valid'], 'training target reach')
    lengths = flags.sum(-1)
    require((lengths.max(1) > 0).all(), 'Empty updates')
    with np.load(folder/'audit.npz', allow_pickle=False) as z:
        exact(z['ticks'], np.array(sorted(train.AUDIT)), 'audit times')
        for t, images in zip(z["ticks"], z["windows"], strict=True):
            # First source frame is the command 16 decisions before this one.
            reference = []
            for p in range(int(t)-17, int(t)):
                for key in ('before', 'after'):
                    reference.append(maze.frame(data[key][p], data['actions'][p], data['lights'][p]))
            exact(images, np.stack(reference[:-1]), 'training window')
    return dict(first=flags[:, :, 0].sum(0).tolist(), frames=lengths.sum(0).tolist(),
                codes=(lengths//4).sum(0).tolist())


def cpu(out):
    folder = out/'demo'
    info = json.loads((folder/'config.json').read_text())
    require(info['vision'] == train.VISION and info['original'] == eight.RANDOM and
            info['movements'] == 500000 and info['lr'] == .00003 and info['seed'] == 46701
            and info['explore'] == .2 and info['first'] == 4 and info['params'] == 2699200, 'Config')
    data = check.load(folder/'stream.npz')
    require(len(data['actions']) == 500000, 'Wrong duration')
    _, held = maze.held_layouts()
    require(len(held) == 899, 'Wrong held layouts')
    stats = events(data, held)
    labels = check_windows(data, folder)
    print('Training game', stats, 'supervised policy and outcome', labels, flush=True)
    require(film_hash(data) == info['video'], 'Independent render did not match')
    loss = np.load(folder/'losses.npy', allow_pickle=False)
    require(loss.shape == (499984, 2) and np.isfinite(loss).all() and (loss >= 0).all(), 'Loss trace')
    for t in train.TICKS:
        w = np.load(folder/f'weights/{t}.npy', allow_pickle=False)
        require(w.dtype == np.float32 and w.shape == (2699200,) and np.isfinite(w).all(), 'Bad predictor')
        require(t or check.digest(w) == eight.RANDOM, 'Unexpected initial weights')
    for t in (516, 499500, 500000):
        state = check.load(folder/f'optimizer/{t}.npz')
        require(state['steps'] == t-16 and (state['v'] >= 0).all(), 'Adam state')
        for k in ('weights', 'm', 'v'):
            require(state[k].shape == w.shape and state[k].dtype == w.dtype and np.isfinite(state[k]).all(), k)
        if t == 500000:
            exact(state['weights'], w, 'last weights')
    print('Verified all 1,000,000 training frames, 499,984 paired updates and optimizer clocks', flush=True)


def segment(data, start, count):
    """Recover the actual input tensors by rendering only the relevant events."""
    take = slice(start, start+count+16)
    batch = {k: x[take] for k, x in data.items()}
    return render(batch), readout(batch['explore'], batch['hit'])


def replay(out, vision):
    folder = out/'demo'
    stream = generate(500000, 46701, .2)
    with np.load(folder/'stream.npz', allow_pickle=False) as z:
        for k, v in stream.items():
            exact(v, z[k], k)
    print("Matched the full game stream and lamps", flush=True)
    for start in (0, 499484):
        a = start+16
        state = check.load(folder/f'optimizer/{a}.npz') if start else None
        model = train.learner(vision, state)
        video, valid = (torch.from_numpy(x).cuda() for x in segment(stream, start, 500))
        losses = torch.empty(500, 2, device='cuda')
        for j in range(500):
            losses[j].copy_(model.pair(video[2*j:2*j+33], valid[j]))
        saved = np.load(folder/'losses.npy', allow_pickle=False)[start:start+500]
        np.testing.assert_array_equal(losses.cpu().numpy(), saved, strict=True)
        expected = check.load(folder/f'optimizer/{a+500}.npz')
        for key, value in train.state_at(model, a+500).items():
            np.testing.assert_array_equal(value, expected[key], strict=True, err_msg=key)
        print("Matched losses, weights, Adam moments and step counts", a+1, 'through', a+500, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task', choices=('audit', 'replay'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--vision', type=Path)
    args = parser.parse_args()
    if args.task == 'audit':
        cpu(args.out)
    else:
        torch.use_deterministic_algorithms(True)
        with torch.cuda.stream(torch.cuda.Stream()):
            replay(args.out, args.vision)
