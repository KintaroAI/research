"""Task 00463. Regenerate the full maze schedule and replay the two training boundaries."""
import argparse
from pathlib import Path

import numpy as np
import torch

from eight_eval import load
import mazecursor as world
import mazecursor_train as train
from priming_audit import require


def same(actual, path):
    with np.load(path, allow_pickle=False) as saved:
        require(set(saved.files) == set(actual), "Reproduction fields changed")
        for key, value in actual.items():
            np.testing.assert_array_equal(value, saved[key], strict=True, err_msg=key)


def schedule(out, parent):
    _, _, last = train.source(parent)
    cases, held = world.held_layouts()
    same(world.probes(cases), out/"probes.npz")
    same(world.stream(last, train.STOP-train.START, held), out/"demo/stream.npz")
    print("Matched every maze, training event, held probe, recovery history and lamp", flush=True)


def segment(tail, data, index, count):
    require(index >= 0 and count > 0 and len(tail) == 31, "Invalid replay window")
    images = world.render(data, max(0, index-31), index+count)
    if index < 31:
        images = np.concatenate([tail[index:], images])
    require(len(images) == count+31, "Replay outside training data")
    return images


def updates(folder, vision, tail, data, state, tick, n=500):
    model = train.restore(vision, state, tick)
    offset = tick-train.START
    pixels = torch.from_numpy(segment(tail, data, offset, n)).cuda()
    values = torch.empty((n, 2), device="cuda")
    for i in range(n):
        values[i].copy_(model.step(pixels[i:i+32][None])[:2])
    expected = np.load(folder/"losses.npy", allow_pickle=False)[offset:offset+n]
    np.testing.assert_array_equal(values.cpu().numpy(), expected, strict=True)
    same(train.state_at(model, tick+n), folder/f"optimizer/{tick+n}.npz")
    print("Matched losses, predictor, Adam moments and clocks for", tick+1, "through", tick+n, flush=True)


def replay(out, parent, vision):
    state, tail, _ = train.source(parent)
    folder = out/"demo"
    data = load(folder/"stream.npz")
    updates(folder, vision, tail, data, state, train.START)
    tick = train.STOP-500
    updates(folder, vision, tail, data, load(folder/f"optimizer/{tick}.npz"), tick)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("out", "parent", "vision"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--schedule", action="store_true")
    args = parser.parse_args()
    if args.schedule:
        schedule(args.out, args.parent)
    else:
        torch.use_deterministic_algorithms(True)
        with torch.cuda.stream(torch.cuda.Stream()):
            replay(args.out, args.parent, args.vision)
