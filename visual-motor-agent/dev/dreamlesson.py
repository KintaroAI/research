"""Task 486. Teach only the opening move of a successful four-movement dream."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from correction_model import check_base
import eight
import longmentor as pair
from pairedbase import initial
import paired_eval as ev
from priming_audit import require
from randommoves import REFERENCE
from ratecontrol_check import exact, manifest, verified
import square_world as strip
from stream_live import save

STOP = 24000
SEED = 48601
WEIGHT = 4/22


def schedule():
    moves = np.empty((STOP, 4, 4), np.int8)
    moves[:, :, 0] = np.arange(4)
    moves[:, :, 1:] = np.random.default_rng(SEED).integers(4, size=(STOP, 4, 3), dtype=np.int8)
    return moves


def select(start, paths):
    """First arrival on a simple route. Check readability even after arriving."""
    cursor, goal, walls = map(int, start)
    when, direction = 5, -1
    for k, path in enumerate(paths):
        if (path[:, :2] < 0).any():
            continue
        seen = {cursor}
        for j, (c, g, w) in enumerate(path, 1):
            if c in seen or g != goal or w != walls:
                break
            if c == goal:
                if j < when:
                    when, direction = j, k
                break
            seen.add(c)
    return (direction, when) if direction >= 0 else (-1, 0)


def imagine(history, lamp, actions, predict, digest):
    """All four openings see the same 24 frames. Restore only the command strip."""
    streams = np.repeat(history[None], 4, axis=0)
    lights = np.repeat(lamp[None], 4, axis=0)
    results = np.empty((4, 4, 64, 64), np.uint8)
    for j, a in enumerate(actions.T):
        issued = ev.append(streams, ev.light(streams[:, -1], a, lights))
        digest.update(issued)
        result = predict(issued)
        results[:, j] = result
        streams = ev.append(issued, ev.light(result, a, lights))
    return results


class Frozen:
    """Four branches in one CUDA graph, independent of the live EMA."""
    def __init__(self, previous, vision):
        self.codec, self.net = initial(vision, 'cuda')
        self.original = {k: v.cpu().clone() for k, v in self.codec.state_dict().items()}
        self.teacher = pair.restore(previous)['teacher']
        vector_to_parameters(torch.from_numpy(self.teacher).cuda(), self.net.parameters())
        self.history = torch.empty((4, 24, 64, 64), device='cuda', dtype=torch.uint8)
        self.graph, self.calls = None, 0

    @torch.no_grad()
    def __call__(self, inputs):
        self.history.copy_(torch.from_numpy(inputs))
        self.calls += 1
        if self.calls <= 8:
            pred = eight.forecast(self.codec, self.net, self.history)
        else:
            if self.graph is None:
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream()):
                    self.pred = eight.forecast(self.codec, self.net, self.history)
            self.graph.replay()
            pred = self.pred
        return pred[:, 0].cpu().numpy()

    def verify(self):
        check_base(self.codec, self.original)
        exact(parameters_to_vector(self.net.parameters()).detach().cpu().numpy(), self.teacher, 'fixed teacher')


def command_error(image, direction, lamp):
    """One full frame's denominator, with gradients only on five 8x8 squares."""
    y = strip.Y
    values = torch.stack([image[y:y+8, x:x+8] for x in strip.X])
    target = np.full((5, 8, 8), strip.OFF, dtype=np.uint8)
    target[direction] = lamp
    return (values-torch.from_numpy(target).to(image.device).float()/255).square().sum()/4096


def lesson_step(model, frames, valid, direction, lamp):
    model.batch.copy_(torch.from_numpy(frames))
    model.valid.copy_(torch.from_numpy(valid))
    model.count += 1
    # Exclude the actual command at the end. No outcome or dream image is a target here.
    history = model.codec.codes(model.batch[None, -25:-1])
    prediction = history[:, -1:]+model.net.ahead_block(history)
    image = model.codec.paint(prediction)[0, 0]
    loss = command_error(image, direction, lamp)
    terms = model.update(additional=WEIGHT*loss)
    forecast = (255*image.detach()).round().clamp_(0, 255).byte().cpu().numpy()
    return terms, forecast, loss.detach().item()


class Lessons:
    def __init__(self, predict):
        self.predict = predict
        self.plan = schedule()
        self.digest = hashlib.sha256()
        self.wall_id = None
        self.dreams, self.lessons = [], []

    def observe(self, tick, state, lamp):
        # The layout generator never reuses a wall mask. Track only elapsed decisions.
        self.index = 0 if self.wall_id != state[2] else self.index+1
        self.wall_id = state[2]
        self.tick, self.lamp = tick, lamp

    def step(self, model, tick, frames, valid):
        require(tick == self.tick, 'Observation out of sync')
        history = frames[-25:-1]
        direction = -1
        if 1 <= self.index <= pair.live.maze.BUDGET-4:
            start = ev.boards(history[-1:])
            require((start[0, :2] >= 0).all(), 'Unreadable live history')
            if start[0, 0] != start[0, 1]:
                actions = self.plan[tick-1]
                results = imagine(history, self.lamp, actions, self.predict, self.digest)
                direction, arrival = select(start[0], ev.boards(results))
                self.dreams.append((tick, results, direction, arrival))
        if direction < 0:
            return model.pair(torch.from_numpy(frames), torch.from_numpy(valid))
        terms, forecast, loss = lesson_step(model, frames, valid, direction, self.lamp)
        self.lessons.append((tick, forecast, loss))
        return terms

    def finish(self, out):
        self.predict.verify()
        require(self.predict.calls == 4*len(self.dreams), 'Incomplete forecasts')
        ticks = np.array([d[0] for d in self.dreams], np.int64)
        save(out/'dreams.npz', dict(ticks=ticks, actions=self.plan[ticks-1],
                                    results=np.asarray([d[1] for d in self.dreams], np.uint8).reshape(-1, 4, 4, 64, 64),
                                    chosen=np.array([d[2] for d in self.dreams], np.int8),
                                    arrival=np.array([d[3] for d in self.dreams], np.int8),
                                    history_sha256=np.array(self.digest.hexdigest())))
        loss = np.array([r[2] for r in self.lessons], np.float32)
        require(np.isfinite(loss).all(), 'Invalid lesson objective')
        save(out/'lessons.npz', dict(ticks=np.array([r[0] for r in self.lessons], np.int64), loss=loss,
                                     forecast=np.asarray([r[1] for r in self.lessons], np.uint8).reshape(-1, 64, 64)))
        print(len(ticks), 'eligible decisions and', len(loss), 'command lessons', flush=True)


def run(out, previous, vision, reference, **paths):
    ref = verified(reference, manifest(reference, REFERENCE), 'mazes.npz')
    lessons = Lessons(Frozen(previous, vision))
    meta = dict(reference=REFERENCE, dream_seed=SEED, command_weight=WEIGHT, dream_teacher=pair.START)
    pair.run(out, previous, vision, **paths, stop=STOP, queries=lessons, metadata=meta)
    with np.load(ref, allow_pickle=False) as a, np.load(out/'mazes.npz', allow_pickle=False) as b:
        for key in ('starts', 'lights'):
            exact(a[key], b[key], 'control schedule')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('play', 'eval'))
    for name in ('out', 'previous', 'reference', 'vision', 'parent', 'control', 'first'):
        parser.add_argument('--'+name, type=Path, required=name not in ('parent', 'control', 'first'))
    args = vars(parser.parse_args())
    torch.use_deterministic_algorithms(True)
    if args.pop('mode') == 'play':
        with torch.cuda.stream(torch.cuda.Stream()):
            run(**args)
    else:
        ev.evaluate(args['out']/'Student', args['vision'], pair.live.BASE+STOP)
