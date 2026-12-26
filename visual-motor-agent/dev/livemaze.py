"""Task 478. One matched pair of fresh 12k maze lives, with and without updates."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from correction_model import check_base
import eight
import mazecursor as maze
import paired_eval
import paired_train as train
from priming_audit import require
from ratecontrol_check import manifest, verified
from salience import save_npy
import square_world as strip
from stream_live import save
import wallpair_train as parent_run

PARENT = 'a5804f629ce68a73e82b31d500d92f24fa3caea590ab23fe9660d06529640d9d'
SEED = 47801
BASE = parent_run.STOP
TICKS = (0, 500, 3000, 6000, 12000)
N = TICKS[-1]
COUNT = N//9+1   # even a shortest game needs eight moves and a click
OPT = (train.WARM+500, N-500, N)
AUDIT = (17, 18, 22, *TICKS[1:], *OPT[:-1])
ARMS = ('Frozen', 'Learn')


def inherited(parent):
    files = manifest(parent, PARENT)

    def get(name):
        return verified(parent, files, 'demo/'+name)

    config = json.loads(get('config.json').read_text())
    require(config['stop'] == BASE and config['lr'] == eight.RATE['demo'] == 3e-5
            and config['first'] == train.FIRST_WEIGHT == 4 and config['vision'] == train.VISION,
            'Unexpected vm453 configuration')
    with np.load(get(f'optimizer/{BASE}.npz'), allow_pickle=False) as z:
        state = dict(z)
    require(int(state['steps']) == BASE-train.WARM == 999984, 'Unexpected Adam clock')
    np.testing.assert_array_equal(state['weights'], np.load(get(f'weights/{BASE}.npy')), strict=True)
    return state


def excluded(first, parent):
    _, seen = maze.held_layouts()
    require(len(seen) == 899, 'Unexpected held list')
    for root, fingerprint in ((first, parent_run.PARENT), (parent, PARENT)):
        path = verified(root, manifest(root, fingerprint), 'demo/stream.npz')
        with np.load(path, allow_pickle=False) as z:
            seen.update(map(int, np.unique(z['before'][:, 2])))
            seen.add(int(z['after'][-1, 2]))
    return seen


def schedule(omit, count=COUNT):
    """Give game i the same layout and lamp textures in both arms, however long i−1 took."""
    rng = random.Random(SEED)
    cursor = rng.randrange(36)
    seen = set(omit)
    starts = np.empty((count, 3), np.int64)
    for j in range(count):
        state, _ = maze.layout(rng, cursor, rng.randint(8, 20), seen)
        starts[j] = state
        seen.add(state[2])
        cursor = state[1]
    lights = strip.lights(count*maze.BUDGET, SEED+1)[:, 0].reshape(count, maze.BUDGET, 8, 8).copy()
    return dict(starts=starts, lights=lights)


def transition(state, action, step, replacement):
    c, g, mask = map(int, state)
    actual = (maze.move(c, action, mask), g, mask)
    hit = c == g and action == 4
    timeout = not hit and step+1 == maze.BUDGET
    return actual, replacement if hit or timeout else actual, hit, timeout


def labels(reset, injected=None):
    """Last 17 events. The later target ends at the current command, before its result."""
    require(reset.shape == (17,), 'Expected one new command and 16 complete pairs')
    if injected is None:
        injected = np.zeros(17, dtype=bool)
    return train.valid_targets(injected, reset)[0]


class Predictor:
    """Static CUDA graph reads the same live weights that the optimizer writes in place."""
    def __init__(self, model):
        self.model = model
        self.history = torch.empty((1, 24, 64, 64), dtype=torch.uint8, device='cuda')
        self.graph = None
        self.calls = 0

    @torch.no_grad()
    def __call__(self, frames):
        self.history[0].copy_(torch.from_numpy(frames))
        self.calls += 1
        if self.calls <= 8:
            prediction = eight.forecast(self.model.codec, self.model.net, self.history)
        else:
            if self.graph is None:
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                    self.prediction = eight.forecast(self.model.codec, self.model.net, self.history)
            self.graph.replay()
            prediction = self.prediction
        return prediction[0, 0].cpu().numpy()


def play(plan, predict, update=None, count=N, *, forced=None, observe=None):
    """An optional precommitted direction replaces the proposal before the result query."""
    if forced is None:
        forced = np.full(count, -1, np.int8)
    require(forced.shape == (count,) and forced.dtype == np.int8
            and ((forced >= -1) & (forced < 4)).all(), 'Invalid direction schedule')
    injected = forced >= 0
    starts, lamps = plan['starts'], plan['lights']
    before = np.empty((count, 3), np.int64)
    actual, after = np.empty_like(before), np.empty_like(before)
    hit, timeout, reset = np.zeros((3, count), bool)
    actions = np.empty(count, np.int8)
    game, step = np.empty((2, count), np.int32)
    policy, outcome = np.empty((2, count, 64, 64), np.uint8)
    film = np.empty((24+2*count, 64, 64), np.uint8)
    state = starts[0]
    film[:24] = maze.frame(state)
    histories = hashlib.sha256()
    j = k = 0
    for i in range(count):
        game[i], step[i], before[i] = j, k, state
        light = lamps[j, k]
        h = i*2
        history = film[h:h+24]
        histories.update(history)
        policy[i] = predict(history)
        proposal = eight.actions(policy[i])
        if observe is not None:
            observe(i+1, tuple(state), light.copy())
        a = actions[i] = forced[i] if injected[i] else proposal
        film[h+24] = maze.frame(state, a, light)
        issued = film[h+1:h+25]
        histories.update(issued)
        outcome[i] = predict(issued)
        # A timeout can reposition the cursor. Keep the attempted move's actual result too.
        replacement = starts[min(j+1, len(starts)-1)]
        actual[i], state, hit[i], timeout[i] = transition(state, a, k, replacement)
        after[i] = state
        film[h+25] = maze.frame(state, a, light)
        reset[i] = hit[i] or timeout[i]
        if reset[i]:
            j, k = j+1, 0
            require(j < len(starts), 'Exhausted maze list')
        else:
            k += 1
        if update is not None and i >= train.WARM:
            update(i+1, film[h-8:h+25], labels(reset[i-16:i+1], injected[i-16:i+1]))
        if (i+1) % 1000 == 0:
            print(i+1, 'games', j, 'clicks', hit.sum(), 'timeouts', timeout.sum(), flush=True)
    return dict(before=before, actual=actual, after=after, game=game, step=step, actions=actions,
                hit=hit, timeout=timeout, policy=policy, outcome=outcome,
                histories=np.array(histories.hexdigest()), frames=np.array(hashlib.sha256(film).hexdigest()))


def snapshot(folder, model, tick):
    clock = BASE+max(0, tick-train.WARM)
    state = train.state_at(model, clock)
    if tick in OPT:
        np.savez(folder/f'optimizer/{tick}.npz', **state)
    if tick in TICKS:
        save_npy(folder/f'weights/{BASE+tick}.npy', state['weights'])


def run(out, first, parent, vision):
    state = inherited(parent)
    omitted = excluded(first, parent)
    plan = schedule(omitted)
    folder = out/'demo'
    (folder/'optimizer').mkdir(parents=True)
    (folder/'weights').mkdir()
    save(out/'mazes.npz', plan)
    config = dict(parent=PARENT, first=parent_run.PARENT, seed=SEED, vision=train.VISION,
                  n=N, warm=train.WARM, params=train.WIDTH, lr=eight.RATE['demo'],
                  weight=train.FIRST_WEIGHT, excluded=len(omitted), age=int(state['steps']),
                  torch=str(torch.__version__), cuda=torch.version.cuda, device=torch.cuda.get_device_name())
    (out/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    losses = torch.empty((N-train.WARM, 2), device='cuda')
    valid = np.empty((len(losses), 2, 8), bool)
    windows = []

    def update(tick, frames, targets):
        offset = tick-1-train.WARM
        valid[offset] = targets
        losses[offset].copy_(model.pair(torch.from_numpy(frames), torch.from_numpy(targets)))
        if tick in AUDIT:
            windows.append(model.batch.cpu().numpy())
        if tick in TICKS or tick in OPT:
            snapshot(folder, model, tick)

    for arm in ARMS:
        model = train.learner(vision, state)
        model.net.requires_grad_(arm == 'Learn')
        original = {k: v.detach().cpu().clone() for k, v in model.codec.state_dict().items()}
        for key, value in train.state_at(model, BASE).items():
            np.testing.assert_array_equal(value, state[key], strict=True)
        print(arm, 'vm453 restored, age', int(state['steps']), flush=True)
        start = time.monotonic()
        if arm == 'Learn':
            snapshot(folder, model, 0)
        data = play(plan, Predictor(model), update if arm == 'Learn' else None)
        require(model.count == (len(losses) if arm == 'Learn' else 0), 'Update count')
        if arm == 'Frozen':
            for key, value in train.state_at(model, BASE).items():
                np.testing.assert_array_equal(value, state[key], strict=True)
        check_base(model.codec, original)
        print(arm, 'updates', model.count, 'vision unchanged, seconds', time.monotonic()-start, flush=True)
        save(out/f'{arm}.npz', data)
        del model, data
    require(torch.isfinite(losses).all(), 'Nonfinite objective')
    save(out/'learning.npz', dict(losses=losses.cpu().numpy(), valid=valid,
                                   windows=np.stack(windows), ticks=np.array(sorted(AUDIT))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('play', 'eval'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--vision', type=Path, required=True)
    parser.add_argument('--first', type=Path)
    parser.add_argument('--parent', type=Path)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    if args.mode == 'play':
        with torch.cuda.stream(torch.cuda.Stream()):
            run(args.out, args.first, args.parent, args.vision)
    else:
        for tick in TICKS:
            paired_eval.evaluate(args.out, args.vision, BASE+tick)
