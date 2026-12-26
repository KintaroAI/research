"""Task 477. Learn relative values of four-step dreams from simulator click returns."""
import argparse
from pathlib import Path
import random

import numpy as np
import torch

from folio_eval import archive
import mazecursor as maze
import mazeplan as p
from priming_audit import require
from ratecontrol_check import manifest, verified
import square_world as strip
from stream_live import save
from wallpair_train import PARENT as FIRST


BASE = 'a5804f629ce68a73e82b31d500d92f24fa3caea590ab23fe9660d06529640d9d'
N, TRAIN, SEED = 1024, 768, 47701
GAMMA = .95
NAMES = ('success', 'miss', 'unclear', 'stay', 'revisit', 'new', 'on_target')


def design(first, parent):
    """Exclude demonstration and evaluation walls, including the warm-up histories."""
    _, seen = maze.held_layouts()
    for folder, fingerprint in ((first, FIRST), (parent, BASE)):
        with np.load(verified(folder, manifest(folder, fingerprint), 'demo/stream.npz')) as z:
            seen.update(map(int, z['before'][:, 2]))
            seen.add(int(z['after'][-1, 2]))
    require(len(seen) == 46841, 'Unexpected excluded set')
    rng = random.Random(SEED)
    starts = np.empty((N, 3), np.int64)
    burn = np.empty(N, np.int8)
    for i in range(N):
        state, _ = maze.layout(rng, rng.randrange(36), rng.randint(8, 20), seen)
        seen.add(state[2])
        starts[i] = state
        burn[i] = rng.randrange(20)
    lamps = strip.lights(N*51, SEED+1)[:, 0].reshape(N, 51, 8, 8)
    return starts, burn, lamps


def advance(history, state, action, light):
    """Only executed commands receive actual simulator feedback."""
    issued = p.light(history[:, -1], action, light)
    moved = state.copy()
    moved[:, 0] = [maze.move(c, a, w) for (c, _, w), a in zip(state, action, strict=True)]
    actual = np.stack([maze.frame(s, a, l) for s, a, l in zip(moved, action, light, strict=True)])
    return np.concatenate((history[:, 2:], issued[:, None], actual[:, None]), axis=1), moved


def examples(starts, burn, lamps, predict):
    n = len(starts)
    state = starts.copy()
    h = np.repeat(np.stack([maze.frame(s) for s in state])[:, None], 24, 1)
    warm = np.full((n, 19), -1, np.int8)
    alive = np.ones(n, bool)
    for i in range(19):
        ids = np.flatnonzero(alive & (i < burn))
        if not len(ids):
            break
        a = p.eight.actions(predict(h[ids]))
        end = (a == 4) & (state[ids, 0] == state[ids, 1])
        alive[ids[end]] = False
        ids, a = ids[~end], a[~end]
        if len(ids):
            warm[ids, i] = a
            h[ids], state[ids] = advance(h[ids], state[ids], a, lamps[ids, i])
    policy = predict(h)
    visible = p.boards(h[:, -1])
    np.testing.assert_array_equal(visible, state, strict=True)
    branches, cursors, goals, _ = p.dream(h, lamps[:, 19], predict, 4)
    # Five true trajectories. Each sees the same board and lamp at the fork.
    actions = np.full((n, 5, 32), -1, np.int8)
    hit = np.zeros((n, 5), np.int16)
    for k in range(5):
        actual, board = h.copy(), state.copy()
        for t in range(32):
            ids = np.flatnonzero(hit[:, k] == 0)
            if not len(ids):
                break
            a = np.full(len(ids), k, np.int8) if t == 0 else p.eight.actions(predict(actual[ids]))
            actions[ids, k, t] = a
            hit[ids[(a == 4) & (board[ids, 0] == board[ids, 1])], k] = t+1
            actual[ids], board[ids] = advance(actual[ids], board[ids], a, lamps[ids, 19+t])
    return dict(starts=starts, burn=burn, warm=warm, origin=visible, policy=policy,
                branches=branches, cursors=cursors, goals=goals, actions=actions, hit=hit)


def features(start, branches, cursors, goals):
    """Seven binary events at each step. Stop at a predicted successful click."""
    require(branches.shape[1:] == (5, 4), 'Expected five 4-step paths')
    won, _, _ = p.signals(start, branches, cursors, goals)
    seen = [np.broadcast_to(start[:, :1], branches.shape[:2])]
    out = []
    active = np.ones_like(seen[0], dtype=bool)
    for t in range(4):
        pos, old = cursors[..., t], seen[-1]
        click, good = branches[..., t] == 4, won[..., t]
        known = (pos >= 0) & (old >= 0)
        move = known & ~click & (pos != old)
        back = (pos[..., None] == np.stack(seen, axis=-1)).any(-1)
        flags = (good, click & ~good, ~click & ~known, ~click & known & (old == pos),
                 move & back, move & ~back, move & (pos == goals[..., t]))
        out.extend(active & flag for flag in flags)
        active &= ~good
        seen.append(pos)
    return np.stack(out, axis=-1).astype(np.float64)


def center(x):
    return x-x.mean(1, keepdims=True)


def returns(hit):
    return np.where(hit > 0, GAMMA**(hit.astype(np.float64)-1), 0.)


def fit(features, reward):
    x = center(features).reshape(-1, 28)
    y = center(reward).ravel()
    return np.linalg.solve(x.T@x+np.eye(28), x.T@y)


def scores(features, weights):
    return np.sum(center(features)*weights, axis=-1).astype(np.float32)


def read(out):
    with np.load(out/'training.npz', allow_pickle=False) as z:
        weights = z['weights']
    require(weights.dtype == np.float64 and weights.shape == (28,) and
            np.isfinite(weights).all(), 'Invalid value weights')

    def critic(policy, start, path, cursors, goals):
        return scores(features(start, path, cursors, goals), weights)
    return critic


def diagnostics(data):
    x, w = data['features'], data['weights']
    reward = returns(data['hit'])
    report = dict(seed=SEED, train=TRAIN, dev=N-TRAIN, gamma=GAMMA, names=list(NAMES),
                  weights=w.reshape(4, 7).tolist())
    for key, rows in (('train_stats', slice(0, TRAIN)), ('dev_stats', slice(TRAIN, N))):
        z = scores(x[rows], w)
        y = reward[rows]
        i = np.arange(len(y))
        choices = [data[k][rows] for k in ('policy', 'origin', 'branches', 'cursors', 'goals')]
        s = {k:float(a.mean()) for k, a in dict(all=y, best=y.max(1),
             greedy=y[i, p.eight.actions(choices[0])], rule=y[i, p.choose(*choices)],
             learned=y[i, p.choose(*choices, z)], mse=(z-center(y))**2,
             baseline_mse=center(y)**2).items()}
        report[key] = dict(**s, clicks=int((y > 0).sum()), successes=int((y.max(1) > 0).sum()))
    return report


@torch.inference_mode()
def train(out, vision, parent, first):
    predict, check = p.load(vision, parent)
    starts, burn, lamps = design(first, parent)
    out.mkdir(exist_ok=True, parents=True)
    parts = []
    for i in range(0, N, 128):
        take = slice(i, i+128)
        parts.append(examples(starts[take], burn[take], lamps[take], predict))
        print('Simulated', i+128, 'five-way forks', flush=True)
    data = {k: np.concatenate([a[k] for a in parts]) for k in parts[0]}
    check()
    data['features'] = features(*[data[k] for k in ('origin', 'branches', 'cursors', 'goals')])
    data['weights'] = fit(data['features'][:TRAIN], returns(data['hit'][:TRAIN]))
    save(out/'training.npz', data)
    report = diagnostics(data)
    archive(out/'critic.json', report, False)
    print('Development', report['dev_stats'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('out', 'vision', 'parent', 'first'):
        parser.add_argument('--'+key, type=Path, required=True)
    train(**vars(parser.parse_args()))
