"""Task 00223. Follow objects across the six observed grids of frozen forecasts.

Grid g ends at origin - 20 + 4*g. Compare the unordered pair at a square's
center at each endpoint. A crossing means the two center tiles differ. The
eight-tick comparison only checks endpoints, so a pair can change and return.

Counts describe physical target transitions per recording, before repeating
the same motions for assignments, saves or models. Pooled rates count each
eligible transition once within a recording and assignment. Then average
equally over recordings, unseen assignments and the six late saves.
"""
import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

import composite_world as W


RECORDINGS = (1001, 3001, 3002, 3003)
UNSEEN = (3, 4, 5)
SAVES = tuple(range(35000, 60001, 5000))
REFERENCE = ("Dense", "Fixed", "Learned")
ROUTERS = ("Motion", "Persist")
# Earlier and later observed grids, indexed from zero. Grids 6 and 7 are blank.
SPANS = {f"g{i}{i+1}": (slice(i, i+1), slice(i+1, i+2)) for i in range(5)}
SPANS.update(last4=SPANS["g45"], pooled4=(slice(0, 5), slice(1, 6)),
             last8=(slice(3, 4), slice(5, 6)), pooled8=(slice(0, 4), slice(2, 6)))


class Index(NamedTuple):
    tile: np.ndarray      # recording, origin, observed grid, law
    clear: np.ndarray     # same shape, fully visible and alone in its center tile
    xy16: np.ndarray      # recording, origin, law, coordinate
    eligible16: np.ndarray


def centers(xy, visible):
    tile = xy[..., 0]//16 + 4*(xy[..., 1]//16)
    alone = (tile[..., None, :] == tile[..., :, None]).sum(-1) == 1
    return tile, alone & (visible == 1)


def index():
    """Appearance changes preserve both the trajectories and drawing order."""
    rows = []
    for seed in RECORDINGS:
        exam = W.exam(seed, 0)
        e, s = exam.regular()
        end = (e[:, None], s[:, None]+np.arange(-20, 1, 4))
        tile, clear = centers(exam.xy[end], exam.visible[end])
        rows.append((tile, clear, exam.xy[e, s+16], exam.visible[e, s+16] >= .5))
    return Index(*(np.stack(field) for field in zip(*rows)))


def subsets(idx):
    """Pair the same target with both controls, so subtraction uses identical trials."""
    masks = {}
    for span, (a, b) in SPANS.items():
        first = idx.clear[:, :, a]
        valid = first & idx.clear[:, :, b]
        changed = idx.tile[:, :, a] != idx.tile[:, :, b]
        masks[span] = {}
        for condition, select in (("cross", changed), ("stay", ~changed)):
            target = valid & select
            group = dict(target=target, paired=target & first.all(axis=-1, keepdims=True))
            if span == "last4":
                group["forecast"] = target & idx.eligible16[:, :, None, :]
            masks[span][condition] = group
    return masks


def counts(masks):
    return {span: {cond: {key: m.sum((1, 2, 3)).tolist() for key, m in group.items()}
                   for cond, group in conditions.items()} for span, conditions in masks.items()}


def selections(paths, tile):
    """Gather the recorded choices by object, independently of their order or score."""
    if (paths.shape != (*tile.shape[:1], len(UNSEEN), *tile.shape[1:3], 16, 2)
            or paths.dtype.kind not in "iu" or paths.min() < 0 or paths.max() >= 20
            or (paths[..., 0] == paths[..., 1]).any()):
        raise ValueError("Expected two different expert IDs per tile")
    ids = paths.astype(np.int32)
    code = 20*ids.min(axis=-1) + ids.max(axis=-1)
    return np.take_along_axis(code, tile[:, None], axis=-1)


def rate(values, mask):
    """Average over targets first. Share geometry across the three recolorings."""
    n = mask.sum((1, 2, 3))
    if (n == 0).any():
        raise ValueError("No eligible targets in a recording")
    per_assignment = (values * mask[:, None]).sum((2, 3, 4)) / n[:, None]
    return float(per_assignment.mean())


def retention(prev, now, group):
    same = now == prev
    # The last axis is law, with one square per law. Each target gets equal
    # weight even if the other two squares happened to use the same pair.
    other = .5*((now == np.roll(prev, 1, -1)).astype(float) + (now == np.roll(prev, -1, -1)))
    retained = rate(same, group["paired"])
    control = rate(other, group["paired"])
    return dict(target_only=rate(same, group["target"]), retained=retained, control=control,
                adjusted=retained-control)


def score(pairs, hit16, masks):
    result = {}
    for span, (a, b) in SPANS.items():
        if pairs is None and span != "last4":
            continue
        result[span] = {}
        for cond, group in masks[span].items():
            row = {} if pairs is None else retention(pairs[:, :, :, a], pairs[:, :, :, b], group)
            if span == "last4":
                row["accuracy16"] = rate(hit16[:, :, :, None, :], group["forecast"])
            result[span][cond] = row
    return result


def read(path, routed, idx, masks):
    with np.load(path, allow_pickle=False) as raw:
        def horizon16(key):
            return np.take(raw[key][:, :, :, 1], UNSEEN, axis=1)

        # Stored detections are indexed in law order, including missing (-1,-1).
        xy = horizon16("xy")
        hit = idx.eligible16[:, None] & (np.square(xy-idx.xy16[:, None]).sum(-1) <= 4)
        if (not np.array_equal(hit, horizon16("hit"))
                or not (horizon16("eligible") == idx.eligible16[:, None]).all()):
            raise ValueError(f"Inconsistent +16 detections or eligibility in {path}")
        pairs = None
        if routed:
            paths = raw["paths"]
            if paths.shape != (4, 6, 128, 8, 16, 2):
                raise ValueError(f"Wrong route shape in {path}")
            pairs = selections(paths[:, UNSEEN, :, :6], idx.tile)
        return score(pairs, hit, masks)


def summarize(folder, routed, idx, masks):
    rows = {str(t): read(folder / f"forecast_{t}.npz", routed, idx, masks) for t in SAVES}
    mean = {}
    for span, conditions in rows[str(SAVES[0])].items():
        mean[span] = {}
        for cond, row in conditions.items():
            mean[span][cond] = {k: float(np.mean([r[span][cond][k] for r in rows.values()]))
                                for k in row}
    return dict(mean=mean, by_save=rows)


def track(out, previous):
    idx = index()
    masks = subsets(idx)
    runs = {}
    record = dict(recordings=RECORDINGS, assignments=UNSEEN, saves=SAVES, counts=counts(masks), runs=runs)
    print("Pooled 4-tick crossing targets with controls per recording",
          record["counts"]["pooled4"]["cross"]["paired"])
    print("Eligible +16 crossing targets per recording", record["counts"]["last4"]["cross"]["forecast"])
    print("Percent. Pooled 4-tick crossings: retained, control, difference. "
          "Then adjusted stay, last crossing, pooled 8-tick crossing, and +16 crossing accuracy.")
    for seed in (1, 2):
        for arm in REFERENCE + ROUTERS:
            name = f"{arm}_s{seed}"
            folder = (previous if arm in REFERENCE else out) / name
            runs[name] = summarize(folder, arm != "Dense", idx, masks)
            mean = runs[name]["mean"]
            values = [None]*6
            if arm != "Dense":
                cross = mean["pooled4"]["cross"]
                values = [cross[k] for k in ("retained", "control", "adjusted")]
                values += [mean[s][c]["adjusted"] for s, c in
                           (("pooled4", "stay"), ("last4", "cross"), ("pooled8", "cross"))]
            values.append(mean["last4"]["cross"]["accuracy16"])
            print(f"{name:12}", " ".join(f"{100*v:6.2f}" if v is not None else "     -" for v in values))
        def adjusted(arm):
            return runs[f"{arm}_s{seed}"]["mean"]["pooled4"]["cross"]["adjusted"]
        change = adjusted("Persist") - adjusted("Motion")
        print(f"Seed {seed} Persist minus Motion {change*100:+.2f} pp, reaches ten points {change >= .10}")
    (out / "tracking.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    track(**vars(parser.parse_args()))
