"""Task 470. Compare two cursor renderings on the same frozen Wan sequences."""
import argparse
from pathlib import Path

import numpy as np

from boardvision_scores import templates
from folio_eval import archive
from priming_audit import require
from square_world import X
from stream_live import save
import wanboard_scores


def book(large):
    """Keep the same 7×7 cell interiors as vm446, discarding the one-pixel gutters."""
    sprites = templates().reshape(5, 7, 7)
    if large:
        # The outermost tips of the 9×9 plus fall in the gutters. A ring covers the plus.
        y, x = np.mgrid[-3:4, -3:4]
        sprites[1] = np.where((abs(x) <= 1) | (abs(y) <= 1), 168, 37)
        sprites[3] = np.where(sprites[2] == 246, 246, sprites[1])
    return sprites.reshape(5, 49)


def read(images, large):
    """Nearest tile by integer SSE and a separate, forced single-cursor guess."""
    n, t = images.shape[:2]
    board = images[..., 16:64, 8:56].reshape(n, t, 6, 8, 6, 8).swapaxes(3, 4)
    tiles = board[..., 1:, 1:].reshape(n, t, 36, 49).astype(np.int32)
    sprites = book(large)
    # The omitted sum of squared input pixels cancels in every cost difference.
    cost = (sprites*sprites).sum(1, dtype=np.int32) - 2*(tiles @ sprites.T)
    labels = cost.argmin(-1).astype(np.uint8)
    labels[(cost == cost.min(-1, keepdims=True)).sum(-1) > 1] = 5
    # Constraining the entire board to exactly one cross selects the tile with
    # greatest reduction in cost. Even a negative reduction may win this test.
    advantage = cost[..., [0, 2, 4]].min(-1) - cost[..., [1, 3]].min(-1)
    peak = advantage.argmax(-1).astype(np.int8)
    peak[(advantage == advantage.max(-1, keepdims=True)).sum(-1) > 1] = -1
    return labels, peak


def measure(images, truth, actions, large):
    labels, peak = read(images, large)
    tied = (labels == 5).any(-1)
    board = (labels == truth).all(-1)
    sums = np.stack([images[..., 4:12, x:x+8].sum((-1, -2), dtype=np.int32) for x in X], -1)
    brightest = sums.max(-1)
    unique = (sums == brightest[..., None]).sum(-1) == 1
    winner = unique & (sums.argmax(-1) == actions)
    command = winner & (brightest >= 7320)  # vm446 midpoint of the dark and lit command sums
    masks = dict(board=board, winner=winner, command=command, joint=board & command)
    for name, kinds in (("cursor", (1, 3)), ("ring", (2, 3)), ("blocks", (4,))):
        masks[name] = ~tied & (np.isin(labels, kinds) == np.isin(truth, kinds)).all(-1)
    location = np.isin(truth, (1, 3))
    require((location.sum(-1) == 1).all(), "Expected one true cursor per frame")
    cursors = np.isin(labels, (1, 3)).sum(-1)
    masks.update(forced=peak == location.argmax(-1), missing=~tied & (cursors == 0),
                 multiple=~tied & (cursors > 1), displaced=~tied & (cursors == 1) & ~masks["cursor"],
                 tied=tied)
    return labels, peak, masks


def counts(masks, error, actions, overlap):
    def frames(m, e):
        return dict(frames=e.size, mae=float(e.mean()/4096) if e.size else None,
                    **{key: int(v.sum()) for key, v in m.items()})

    def group(rows, length):
        subset = {k: v[rows, -length:] for k, v in masks.items()}
        e = error[rows, -length:]
        return dict(clips=len(e), all_joint=int(subset["joint"].all(1).sum()),
                    all_commands=int(subset["command"].all(1).sum()), all_board=int(subset["board"].all(1).sum()),
                    **frames(subset, e))

    refresh = (actions[:, -8:] == 4).any(1)
    stats = dict(all=group(slice(None), actions.shape[1]), tail=group(slice(None), 8),
                 refresh=group(refresh, 8), stable=group(~refresh, 8),
                 by_step={k: v.sum(0).tolist() for k, v in masks.items()})
    for key, mask in (("overlap", overlap), ("separate", ~overlap)):
        keep = mask[:, -8:]
        stats[key] = frames({k: v[:, -8:][keep] for k, v in masks.items()}, error[:, -8:][keep])
    return stats


def paired(small, large, overlap):
    def changes(a, b):
        return dict(both=int((a & b).sum()), gained=int((~a & b).sum()), lost=int((a & ~b).sum()),
                    neither=int((~a & ~b).sum()))

    pairs = {}
    for group, length, keep in (("all", overlap.shape[1], None), ("tail", 8, None),
                                ("overlap", 8, overlap), ("separate", 8, ~overlap)):
        row = pairs[group] = {}
        for key in small:
            a, b = small[key][:, -length:], large[key][:, -length:]
            if keep is not None:
                selected = keep[:, -length:]
                a, b = a[selected], b[selected]
            elif key == "joint":
                row["all_joint"] = changes(a.all(1), b.all(1))
            row[key] = changes(a, b)
    return pairs


def score(data):
    actions = data["actions"]
    truth, _ = read(data["original"], False)
    require((truth < 5).all(), "Ambiguous clean tiles")
    np.testing.assert_array_equal(read(data["enlarged"], True)[0], truth, strict=True)
    overlap = (truth == 3).any(-1)
    arrays = dict(truth=truth, overlap=overlap)
    table, flags = {}, {}
    for name, reference in (("small", "original"), ("large", "enlarged")):
        images = data[name]
        labels, peak, masks = measure(images, truth, actions, name == "large")
        arrays[name+"_labels"], arrays[name+"_peak"] = labels, peak
        arrays.update({name+"_"+key: v for key, v in masks.items()})
        error = np.abs(images.astype(np.int16)-data[reference]).sum((-1, -2))
        table[name] = counts(masks, error, actions, overlap)
        flags[name] = masks
    table["paired"] = paired(flags["small"], flags["large"], overlap)
    return arrays, table


def summarize(out):
    with np.load(out/"Warm.npz", allow_pickle=False) as z:
        data = dict(z)
    for name in ("original", "enlarged", "small", "large"):
        require(data[name].shape == (180, 32, 64, 64) and data[name].dtype == np.uint8, name)
    a = data["actions"]
    require(a.shape == (180, 32) and a.dtype == np.int8 and ((0 <= a) & (a < 5)).all(), "Commands")
    arrays, table = score(data)
    baseline = wanboard_scores.score(data["small"], data["original"], a)
    for group, values in baseline.items():
        require(all(v == table["small"][group][k] for k, v in values.items()), "vm446 score mismatch")
    save(out/"scores.npz", arrays)
    archive(out/"summary.json", table, False)
    for key in ("small", "large"):
        print(key, table[key]["tail"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    summarize(parser.parse_args().out)
