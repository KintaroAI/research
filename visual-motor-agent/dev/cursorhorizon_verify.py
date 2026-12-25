"""Task 00451. Independently audit dream starts, pixel readout and simulator outcomes."""
import argparse
from pathlib import Path

import numpy as np

import cursor_check as cursor
import cursorblock_check as obstacle
from cursor_check import array, move, require
from ratecontrol_check import exact, manifest, verified
import square_check

PARENT = "dd4cc163bc90cb251d54d5db7dfdbce0cd253a0430d6c34983bddbe5ec00bc59"
LIMIT = 12


def clear_starts(rows, blocks):
    """Take the first real target start for each pair, excluding intermediate observations."""
    first = {}
    for i in np.flatnonzero((rows[:, 3] != 0) | np.r_[False, rows[:-1, 1] != rows[:-1, 2]]):
        c, g = rows[i, :2]
        first.setdefault((c, g), blocks[i, 0])
    return np.array([(c, g, b) for (c, g), b in first.items()], np.int16)


def groups(source):
    starts, legal = cursor.trials()
    cursor.check_layouts(starts)
    empty = starts[:180].copy()
    empty[:, 2] = -1
    blocked = obstacle.trials()[72:216]
    with np.load(source("demos.npz"), allow_pickle=False) as f:
        rows = array(f["teach"], (1000000, 4), np.uint8, "demonstrations")
        blocks = array(f["blocks"], (1000000, 2), np.uint8, "obstacles")
        clear = clear_starts(rows, blocks)
    require(len(clear) == 672 and set(map(tuple, clear[:, :2])) == set(map(tuple, legal)),
            "Incomplete practice pairs")
    return {b"empty": empty, b"clear": clear, b"blocked": blocked}


def commands(predictions):
    patches = np.stack([predictions[:, :, :4, 4:12, x:x+8] for x in range(8, 49, 10)], axis=3)
    return square_check.decode(patches), patches[:, 0]


def opening(source, name, starts, actions, patches):
    """Compare every opening patch to the same frozen student's original open tests."""
    prefix, index = ("", slice(180)) if name == b"empty" else ("block_", slice(72, 216))
    with np.load(source(f"demos/Ramp/forecasts/{prefix}1000000.npz"), allow_pickle=False) as old:
        expected = old["starts"][index].copy()
        if not prefix:
            expected[:, 2] = -1
        exact(starts, expected, "opening layouts")
        exact(actions, old["actions"][index, 0], "opening commands")
        exact(patches, old["squares"][index, 0], "opening forecasts")


def locate(mask):
    """Retain one unambiguous position or a distinct code for zero or multiple cells."""
    n = mask.sum(axis=-1)
    return np.where(n == 1, mask.argmax(axis=-1), np.where(n == 0, -1, -2)).astype(np.int16)


def tiles(frames, bank=None):
    """Use four times the mean. Raw errors stay integral, codec errors use float64."""
    if bank is None:
        book = square_check.render()[:, :, 17:24, 9:16]
        templates = np.stack([book[1, 1], book[0, 1], book[1, 0], book[0, 0],
                              np.full((7, 7), 122, np.uint8)]).astype(np.int32)*4
    else:
        array(bank, (36, 5, 7, 7), np.float32, "codec templates")
        require(bank.min() >= 0 and bank.max() <= 255, "Out-of-range codec templates")
        templates = bank.transpose(1, 0, 2, 3).astype(np.float64)*4
    values = frames.sum(axis=-3, dtype=np.int32)
    cells = np.stack([values[..., 17+8*y:24+8*y, 9+8*x:16+8*x]
                      for y in range(6) for x in range(6)], axis=-3)
    errors = np.stack([np.square(cells-template).sum(axis=(-2, -1)) for template in templates], axis=-1)
    kind = errors.argmin(axis=-1)
    return np.stack([locate((kind == 1) | (kind == 3)), locate((kind == 2) | (kind == 3)),
                     locate(kind == 4)], axis=-1)


def simulator(starts, actions, decoded):
    """Replay open-loop commands only. The first successful click ends all scored boards."""
    n, turns = actions.shape
    actual = np.repeat(starts[:, None], turns+1, axis=1)
    hit = np.zeros(n, np.int16)
    for t, act in enumerate(actions.T):
        c, g, b = actual[:, t].T
        dest = move(c, act)
        done = hit > 0
        actual[:, t+1, 0] = np.where(done | (dest == b), c, dest)
        hit[~done & (act == b"C") & (c == g)] = t+1
    valid = (hit[:, None] == 0) | (np.arange(1, turns+1) < hit[:, None])
    correct = valid & (decoded == actual[:, 1:]).all(axis=-1) & (actions != b"?")
    prefix = np.logical_and.accumulate(correct, axis=1)
    return dict(actual=actual, hit=hit, valid=valid, correct=correct, prefix=prefix)


def verify(out, parent):
    files = manifest(parent, PARENT)

    def source(key):
        return verified(parent, files, key)

    layouts = groups(source)
    n = sum(map(len, layouts.values()))
    with np.load(out/"dreams.npz", allow_pickle=False) as data:
        group = array(data["group"], (n,), "S12", "groups")
        starts = array(data["starts"], (n, 3), np.int16, "starts")
        predictions = array(data["predictions"], (n, LIMIT, 8, 64, 64), np.uint8, "dream forecasts")
        actions, patches = commands(predictions)
        exact(actions, data["actions"], "commands")
        decoded = np.concatenate([tiles(predictions[i:i+64, :, 4:]) for i in range(0, n, 64)])
        exact(decoded, data["decoded"], "decoded boards")
        bank = data["bank"]
        calibrated = np.concatenate([tiles(predictions[i:i+64, :, 4:], bank) for i in range(0, n, 64)])
        exact(calibrated, data["calibrated"], "calibrated boards")
        replay = simulator(starts, actions, decoded)
        for key, value in replay.items():
            exact(value, data[key], key)
        for name, expected in layouts.items():
            rows = group == name
            exact(starts[rows], expected, "starts "+name.decode())
            if name != b"clear":
                opening(source, name, expected, actions[rows, 0], patches[rows])
            print(name.decode(), int(rows.sum()), "trials, verified", int(replay["valid"][rows].sum()),
                  "pre-click boards,", int(np.count_nonzero(replay["hit"][rows])), "clicks.", flush=True)
    print("Matched all 324 archived opening commands and their forecast patches.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent"):
        parser.add_argument("--"+name, type=Path, required=True)
    verify(**vars(parser.parse_args()))
