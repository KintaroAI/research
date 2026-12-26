"""Task 468. Continue vm452 and deliberately attempt internal walls as interventions."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from correction_model import check_base
import mazecursor as maze
import paired_train as prior
from pair_stream import render
from priming_audit import require
from ratecontrol_check import manifest, verified
from salience import save_npy
import square_world as strip
from stream_live import save

PARENT = '0a5895326249a818e14ca9687c5cb350347c8b411bd48be268d69eb9359da63b'
START, STOP = 500000, 1000000
TICKS = tuple(range(START, STOP+1, 100000))
REPLAY = (START+500, STOP-500, STOP)
AUDIT = sorted({*range(START+1, START+18), *REPLAY, STOP-499, *TICKS[1:]})
WORLD, WALL = 46801, .25


def source(parent):
    files = manifest(parent, PARENT)

    def path(name):
        return verified(parent, files, 'demo/'+name)

    config = json.loads(path('config.json').read_text())
    require(config['movements'] == START and config['vision'] == prior.VISION
            and config['lr'] == prior.eight.RATE['demo'], 'Unexpected vm452')
    with np.load(path('optimizer/500000.npz'), allow_pickle=False) as z:
        state = dict(z)
    require(int(state['steps']) == START-prior.WARM, 'Wrong optimizer age')
    np.testing.assert_array_equal(state['weights'], np.load(path('weights/500000.npy')), strict=True)
    with np.load(path('stream.npz'), allow_pickle=False) as z:
        history = {k: z[k][-prior.WARM:].copy() for k in z.files}
    with np.load(path('audit.npz'), allow_pickle=False) as z:
        require(z['ticks'][-1] == START, 'Wrong parent audit')
        # The final audited window ends at the command. The stream also has its result.
        np.testing.assert_array_equal(z['windows'][-1, 2:], render(history)[:-1], strict=True)
    return state, history


def walls(c, mask):
    return [a for a, v in enumerate(maze.ADJ[c]) if v != c and mask & (1 << v)]


def generate(last, count=STOP-START):
    _, held = maze.held_layouts()
    rng = random.Random(WORLD)
    before = np.empty((count, 3), np.int64)
    after = np.empty_like(before)
    actions = np.empty(count, np.int8)
    explore, hit, forced = np.zeros((3, count), bool)
    state = tuple(map(int, last))
    for j in range(count):
        c, g, mask = state
        before[j] = state
        contacts = walls(c, mask)
        if c == g:
            a = 4
            hit[j] = True
            state, _ = maze.layout(rng, c, rng.randint(8, 20), held)
        else:
            if contacts and rng.random() < WALL:
                a = rng.choice(contacts)
                forced[j] = explore[j] = True
            elif rng.random() < prior.INTERVENTION:
                a = rng.randrange(5)
                explore[j] = True
            else:
                a = maze.teacher(c, g, mask)
            state = (maze.move(c, a, mask), g, mask)
        after[j] = state
        actions[j] = a
    require((after[forced] == before[forced]).all() and explore[forced].all(), 'Wall moved cursor')
    return dict(before=before, after=after, actions=actions, explore=explore, hit=hit,
                lights=strip.lights(count, WORLD+1)[:, 0].copy(), forced=forced)


def join(history, data):
    return {k: np.concatenate((v, data[k])) for k, v in history.items()}


def snapshot(folder, model, tick):
    state = prior.state_at(model, tick)
    if tick in REPLAY:
        np.savez(folder/f'optimizer/{tick}.npz', **state)
    if tick in TICKS:
        save_npy(folder/f'weights/{tick}.npy', state['weights'])


def train(out, parent, vision):
    state, tail = source(parent)
    model = prior.learner(vision, state)
    for key, value in prior.state_at(model, START).items():
        np.testing.assert_array_equal(value, state[key], strict=True)
    original = {k: v.detach().cpu().clone() for k, v in model.codec.state_dict().items()}
    folder = out/'demo'
    (folder/'optimizer').mkdir(parents=True)
    (folder/'weights').mkdir()
    snapshot(folder, model, START)
    print('Restored vm452 and both Adam moments at', int(state['steps']), 'updates', flush=True)
    data = generate(tail['after'][-1])
    save(folder/'stream.npz', data)
    joined = join(tail, data)
    valid = prior.valid_targets(joined['explore'], joined['hit'])
    require(valid.shape == (STOP-START, 2, 8) and valid[:, :, 0].any(1).all(), 'Training masks')
    save(folder/'masks.npz', dict(valid=valid))
    video = render(joined)
    print('Extra wall attempts', data['forced'].sum(), 'total exploration', data['explore'].sum(),
          'successful clicks', data['hit'].sum(), 'first frames supervised', valid[:, :, 0].sum(0), flush=True)
    info = dict(start=START, stop=STOP, parent=PARENT, lr=model.opt.lr, vision=prior.VISION, seed=WORLD,
                wall=WALL, explore=prior.INTERVENTION, first=prior.FIRST_WEIGHT, params=prior.WIDTH,
                video=hashlib.sha256(video).hexdigest(), device=torch.cuda.get_device_name(),
                torch=torch.__version__, cuda=torch.version.cuda)
    (folder/'config.json').write_text(json.dumps(info, indent=2)+'\n')
    film, mask = torch.from_numpy(video).cuda(), torch.from_numpy(valid).cuda()
    losses = torch.empty((len(valid), 2), device='cuda')
    windows = []
    start = time.monotonic()
    for i in range(STOP-START):
        t = i+1+START
        losses[i].copy_(model.pair(film[2*i:2*i+33], mask[i]))
        if t in AUDIT:
            windows.append(model.batch.cpu().numpy())
        if t in TICKS or t in REPLAY:
            snapshot(folder, model, t)
        if t % 5000 == 0 or t in REPLAY:
            recent = losses[i-499:i+1].mean(0).tolist()
            require(np.isfinite(recent).all(), 'Nonfinite objective')
            print(t, 'updates', t-prior.WARM, 'losses', *recent,
                  'seconds', round(time.monotonic()-start, 2), flush=True)
    require(model.count == STOP-START and torch.isfinite(losses).all(), 'Incomplete run')
    check_base(model.codec, original)
    np.save(folder/'losses.npy', losses.cpu().numpy(), allow_pickle=False)
    save(folder/'audit.npz', dict(ticks=np.array(AUDIT), windows=np.stack(windows)))
    print('Verified frozen vision and', model.count, 'new updates', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'parent', 'vision'):
        parser.add_argument('--'+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(parser.parse_args()))
