"""Task 00461. Read each game frame, with an independent test of the command signal."""
import argparse
from pathlib import Path

import numpy as np

from folio_eval import archive
from priming_audit import require
import square_world as strip
from visionloop_objects import classify


def labels(pixels):
    n, t = pixels.shape[:2]
    return classify(pixels.reshape(-1, 4, 64, 64)).reshape(n, t, 36)


def measurements(pixels, target, actions):
    truth = labels(target)
    actual = labels(pixels)
    require((truth < 5).all(), "Unclear original tile")
    board = (actual == truth).all(2)
    values = np.stack([pixels[:, :, 4:12, x:x+8].sum((-2, -1), dtype=np.int32)
                       for x in strip.X], 2)
    peak = values.max(2)
    unique = (values == peak[..., None]).sum(2) == 1
    winner = unique & (values.argmax(2) == actions)
    command = winner & (peak >= 64*114.375)
    masks = dict(board=board, winner=winner, command=command, joint=board & command)
    for name, kinds in (("cursor", (1, 3)), ("ring", (2, 3)), ("blocks", (4,))):
        same = np.isin(actual, kinds) == np.isin(truth, kinds)
        masks[name] = same.all(2) & (actual != 5).all(2)
    error = np.abs(pixels.astype(np.int16)-target).sum((-1, -2))
    return masks, error


def score(pixels, target, actions):
    masks, error = measurements(pixels, target, actions)
    length = min(8, actions.shape[1])
    click = (actions[:, -length:] == 4).any(1)

    def group(rows, steps):
        keep = rows, slice(-steps, None)
        q = {name: v[keep] for name, v in masks.items()}
        differences = error[keep]
        return dict(clips=len(differences), frames=differences.size,
                    mae=float(differences.mean()/4096) if differences.size else None,
                    all_joint=int(q["joint"].all(1).sum()), all_commands=int(q["command"].all(1).sum()),
                    all_board=int(q["board"].all(1).sum()), **{k: int(v.sum()) for k, v in q.items()})

    return dict(all=group(slice(None), actions.shape[1]), tail=group(slice(None), length),
                refresh=group(click, length), stable=group(~click, length),
                by_step={k: v.sum(0).tolist() for k, v in masks.items()})


def summarize(out):
    table = {}
    for name in ("Warm", "Clean", "Noisy"):
        with np.load(out/f"{name}.npz", allow_pickle=False) as data:
            table[name] = {}
            target, actions = data["target"], data["actions"]
            for key in ("Moving", "Wan"):
                stats = table[name][key] = score(data[key], target, actions)
                print(name, key, stats["tail"], flush=True)
    archive(out/"summary.json", table, False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    summarize(ap.parse_args().out)
