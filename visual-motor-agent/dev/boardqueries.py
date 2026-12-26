"""Task 482. Extra one-step board predictions on disposable copies of real states."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from eight_verify import load
import longmentor as pair
import mazecursor as maze
from priming_audit import require
from randommoves import schedule, REFERENCE
from ratecontrol_check import exact, manifest, verified
from stream_live import save

RANDOM_RUN = '2b87c22961687de84617c4dd9ffb2b278444374631a1b93189682144117a237f'
WEIGHT = 4/22  # one immediate frame in two complete windows, each weighted 4 + 7


def simulate(state, direction, lamp):
    """One move on the copied board, even when the live move ends the current maze."""
    c, goal, walls = map(int, state)
    after = (maze.move(c, int(direction), walls), goal, walls)
    return after, maze.frame((c, goal, walls), direction, lamp), maze.frame(after, direction, lamp)


def board_error(prediction, target):
    return (prediction[..., 16:, :]-target[..., 16:, :].float()/255).square().mean()


def query_step(model, frames, valid, command, target):
    """Take a single eager update on the usual pair and this one additional outcome."""
    # The final element is the live command. Substitute only on the copy.
    past = np.concatenate((frames[-24:-1], command[None]))
    model.batch.copy_(torch.from_numpy(frames))
    model.valid.copy_(torch.from_numpy(valid))
    model.count += 1
    device = model.batch.device
    history = model.codec.codes(torch.from_numpy(past[None]).to(device))
    codes = history[:, -1:]+model.net.ahead_block(history)
    image = model.codec.paint(codes)[0, 0]
    loss = board_error(image, torch.from_numpy(target).to(device))
    terms = model.update(additional=WEIGHT*loss)
    forecast = (255*image.detach()).round().clamp_(0, 255).byte().cpu().numpy()
    return terms, forecast, loss.detach().item(), hashlib.sha256(past).hexdigest().encode()


class Queries:
    def __init__(self, direction):
        self.direction = direction
        self.ticks = np.flatnonzero(direction >= 0).astype(np.int64)+1
        n = len(self.ticks)
        self.before, self.after = np.empty((2, n, 3), np.int64)
        self.command, self.target, self.forecast = np.empty((3, n, 64, 64), np.uint8)
        self.mse = np.empty(n, np.float32)
        self.input_sha256 = np.empty(n, 'S64')
        self.index = 0

    def observe(self, tick, state, lamp):
        direction = self.direction[tick-1]
        if direction >= 0:
            j = self.index
            require(tick == self.ticks[j], 'Missing query')
            self.before[j] = state
            self.after[j], self.command[j], self.target[j] = simulate(self.before[j], direction, lamp)

    def step(self, model, tick, frames, valid):
        if self.direction[tick-1] < 0:
            return model.pair(torch.from_numpy(frames), torch.from_numpy(valid))
        j = self.index
        require(tick == self.ticks[j], 'Query alignment')
        terms, self.forecast[j], self.mse[j], self.input_sha256[j] = query_step(
            model, frames, valid, self.command[j], self.target[j])
        self.index += 1
        return terms

    def finish(self, out):
        require(self.index == len(self.ticks) and np.isfinite(self.mse).all(), 'Incomplete queries')
        save(out/'queries.npz', {k: v for k, v in vars(self).items() if isinstance(v, np.ndarray)})
        print('Simulator queries', self.index, flush=True)


def run(reference, random_run, **paths):
    directions = schedule()
    f = manifest(random_run, RANDOM_RUN)
    injections = load(verified(random_run, f, 'injections.npz'))
    exact(directions, injections['forced'], 'vm466 draws')
    verified(reference, manifest(reference, REFERENCE), 'mazes.npz')
    queries = Queries(directions)
    require(len(queries.ticks) == 2400 and queries.ticks.min() > pair.START, 'Query positions')
    metadata = dict(reference=REFERENCE, random_run=RANDOM_RUN, query_weight=WEIGHT, query_count=len(queries.ticks))
    pair.run(**paths, queries=queries, metadata=metadata)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'previous', 'vision', 'parent', 'control', 'first', 'reference', 'random-run'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = vars(parser.parse_args())
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(**args)
