"""Task 00225. Paired forecast and route comparisons on the three unseen combinations.

Pool origins within each recording and assignment, then weight those cells,
draws and late saves equally. Losses and gains are fractions of *all* eligible
targets. Loss means only normal was correct. Delta is normal minus intervention.
"""
import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

import coop_tracking as K
import motion_tracking as T


HORIZONS = (8, 16, 32)
DRAWS = (0, 1, 2, 3)
SAVES = T.SAVES
# Six input grids per pass. Each pass also copies the final grid to two blank slots.
PASSES = np.array([[i, i+1, i+2, i+3, i+4, i+5, i+5, i+5] for i in (0, 2, 4, 6)])


class Masks(NamedTuple):
    eligible: np.ndarray  # recording, origin, horizon, object
    cross16: np.ndarray   # recording, origin, object
    near16: np.ndarray


def masks():
    """The original crossing and proximity definitions from vm-00208 and vm-00209."""
    index = T.index()
    cross = T.subsets(index)["last4"]["cross"]["forecast"]
    xy, visible, eligible = [], [], []
    for seed in T.RECORDINGS:
        exam = T.W.exam(seed, 0)
        e, s = exam.regular()
        grid = (e[:, None], s[:, None]+np.arange(-20, 1, 4))
        xy.append(exam.xy[grid])
        visible.append(exam.visible[grid])
        eligible.append(exam.visible[e[:, None], s[:, None]+HORIZONS] >= .5)
    near = K.cases(np.stack(xy), np.stack(visible), index).masks["near16"]
    return Masks(np.stack(eligible), cross[:, :, 0], near[:, :, 0])


def counts(m):
    """Denominators per recording, before repeating the trajectories for each assignment."""
    return dict(accuracy=m.eligible.sum((1, 3)).tolist(), joint=m.eligible.all(-1).sum(1).tolist(),
                cross16=m.cross16.sum((1, 2)).tolist(), near16=m.near16.sum((1, 2)).tolist())


def rate(numerator, denominator):
    if not np.all(denominator > 0):
        raise ValueError("No eligible cases in a recording or assignment")
    return (numerator / denominator).mean((0, 1)).tolist()


def score(hit, m, normal=None):
    valid = m.eligible[:, None]
    n = valid.sum((2, 4))

    def individual(values):
        return rate(values.sum((2, 4)), n)

    def subset(mask):
        return rate((hit[:, :, :, 1] & mask[:, None]).sum((2, 3)), mask[:, None].sum((2, 3)))

    if (hit & ~valid).any():
        raise ValueError("Hit on an ineligible target")
    result = dict(accuracy=individual(hit), joint=rate(hit.all(-1).sum(2), valid.all(-1).sum(2)),
                  cross16=subset(m.cross16), near16=subset(m.near16))
    if normal is not None:
        lost = normal & ~hit
        gained = ~normal & hit
        result.update(lost=individual(lost), gained=individual(gained), both=individual(normal & hit),
                      neither=individual(valid & ~normal & ~hit),
                      delta=individual(lost.astype(np.int8)-gained))
    return result


def changes(ids, active, source):
    """Observed and predicted count six distinct grids each. Effective counts
    every active dispatch across the four passes, including overlapping history
    and blank slots. All_tiles divides this same numerator by every tile slot.
    """
    tiles = np.arange(16)
    movable = active & (active.sum(-1, keepdims=True) > 1)
    # A bijection on the active tiles preserves the exact pair multiset and
    # workload. Each repeated or blank grid uses the same bijection again.
    if not (np.sort(source, axis=-1) == tiles).all() or not np.array_equal(source != tiles, movable):
        raise ValueError("Invalid permutation or moved inactive tile")
    pairs = np.sort(ids, axis=-1)
    reassigned = np.take_along_axis(pairs, source[..., None], axis=-2)
    changed = (reassigned != pairs).any(axis=-1)

    def totals(mask):
        # Keep one count per recording, assignment and chronological grid.
        return mask.sum(axis=(2, 4))

    diff, base = totals(changed), totals(active)
    weight = np.bincount(PASSES.ravel(), minlength=12)
    effective = diff @ weight
    return dict(observed=rate(diff[..., :6].sum(-1), base[..., :6].sum(-1)),
                predicted=rate(diff[..., 6:].sum(-1), base[..., 6:].sum(-1)),
                effective=rate(effective, base @ weight),
                all_tiles=rate(effective, active.shape[2]*16*PASSES.size))


def routes(path, normal):
    with np.load(path, allow_pickle=False) as archive:
        ids, active, source = (archive[k] for k in ("ids", "active", "source"))
    shape = (4, 3, 128, 12, 16)
    if (ids.shape != (*shape, 2) or ids.dtype != np.uint8 or ids.max() >= 20
            or (ids[..., 0] == ids[..., 1]).any() or active.shape != shape or active.dtype != bool
            or source.shape != (4, *shape) or source.dtype != np.uint8
            or not np.array_equal(ids[:, :, :, PASSES[0]], normal)):
        raise ValueError(f"Wrong route archive or first-pass mismatch at {path}")
    return [changes(ids, active, source[d]) for d in DRAWS]


def read(data, m, original=False):
    subset = slice(3, 6) if original else slice(None)
    hit, valid = (data[k][:, subset] for k in ("hit", "eligible"))
    expected = (4, 3, 128, 3, 3)
    if (hit.shape != expected or valid.shape != expected or hit.dtype != bool or valid.dtype != bool
            or not (valid == m.eligible[:, None]).all()
            or not np.array_equal(hit.all(-1), data["joint"][:, subset])
            or not np.array_equal(valid.all(-1), data["joint_eligible"][:, subset])):
        raise ValueError("Unexpected eligible targets or joint outcomes")
    return hit


def verify_removal(current, prior):
    """The earlier 60k removal and this one must match on every saved output."""
    if set(current.files) != set(prior.files):
        raise ValueError("Different removal record keys")
    for key in current.files:
        if not np.array_equal(current[key], prior[key][:, 3:6]):
            raise ValueError(f"Different 60k removal record for {key}")


def average(rows):
    if isinstance(rows[0], dict):
        return {key: average([row[key] for row in rows]) for key in rows[0]}
    return np.mean(rows, axis=0).tolist()


def summarize(folder, prior, m):
    saves, draws = {}, {}
    for t in SAVES:
        with np.load(prior / f"forecast_{t}.npz", allow_pickle=False) as data:
            normal = read(data, m, original=True)
            fractions = routes(folder / f"routes_{t}.npz", data["paths"][:, 3:6])
        with np.load(folder / f"removed_{t}.npz", allow_pickle=False) as data:
            removed = score(read(data, m), m, normal)
            if t == 60000:
                with np.load(prior / "ablate.npz", allow_pickle=False) as old:
                    verify_removal(data, old)
        by_draw = {}
        for d in DRAWS:
            with np.load(folder / f"shuffle_{t}_{d}.npz", allow_pickle=False) as data:
                shuffled = score(read(data, m), m, normal)
            by_draw[str(d)] = dict(**shuffled, changed=fractions[d])
        draws[str(t)] = by_draw
        saves[str(t)] = dict(normal=score(normal, m), removed=removed, shuffled=average(list(by_draw.values())))
    per_draw = {str(d): average([row[str(d)] for row in draws.values()]) for d in DRAWS}
    return dict(mean=average(list(saves.values())), by_save=saves, by_draw=per_draw, draws_by_save=draws)


def percent(seq):
    return " ".join(f"{100*x:.2f}" for x in seq)


def tables(out, previous, motion, coop):
    m = masks()
    runs = {}
    summary = dict(recordings=T.RECORDINGS, assignments=T.UNSEEN, horizons=HORIZONS, draws=DRAWS,
                   saves=SAVES, counts=counts(m), runs=runs)
    print("Eligible cases per recording", summary["counts"])
    for arm, root in (("Fixed", previous), ("Persist", motion), ("Coop", coop)):
        passes = []
        for seed in (1, 2):
            name = f"{arm}_s{seed}"
            runs[name] = run = summarize(out / name, root / name, m)
            shuffled = run["mean"]["shuffled"]
            passes.append(shuffled["delta"][1] >= .02)
            print(name, "accuracy +8 +16 +32, joint, +16 crossing and near (%)")
            for cond, s in run["mean"].items():
                print(" ", cond, percent([*s["accuracy"], *s["joint"], s["cross16"], s["near16"]]))
            print("  +16 normal minus shuffled by save (pp)",
                  percent(s["shuffled"]["delta"][1] for s in run["by_save"].values()))
            print("  by draw (pp)", percent(s["delta"][1] for s in run["by_draw"].values()))
            print("  +16 delta, lost, gained (pp)", percent(shuffled[k][1] for k in ("delta", "lost", "gained")))
            print("  changed observed, predicted, effective, all tiles (%)", percent(shuffled["changed"].values()))
        print(arm, "reaches two points in both seeds", all(passes))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "previous", "motion", "coop"):
        parser.add_argument("--"+flag, type=Path, required=True)
    tables(**vars(parser.parse_args()))
