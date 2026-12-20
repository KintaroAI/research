"""Task 00226. Compare corrected forecasts with shuffled and disabled corrections.

Normal is the reference for both paired comparisons. Lost means normal alone
hit the target, gained means the alternative alone did. Joint flips use only
origins with all three targets eligible. Every block routes all 16 locations.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import shuffle_tables as S


SAVES, DRAWS = S.SAVES, S.DRAWS
GRID = (4, 3, 128, 4, 16)


def score(hit, masks, normal=None):
    """Use the same individual, joint, crossing and nearby definitions as vm-00210."""
    result = S.score(hit, masks, normal)
    if normal is None:
        return result
    valid = masks.eligible[:, None].all(-1)
    ref, trial = normal.all(-1), hit.all(-1)
    lost, gained = ref & ~trial, ~ref & trial

    def share(event):
        return S.rate((event * valid).sum(2), valid.sum(2))

    result.update(joint_lost=share(lost), joint_gained=share(gained), joint_both=share(ref & trial),
                  joint_neither=share(~ref & ~trial), joint_delta=share(lost.astype(np.int8)-gained))
    return result


def sources():
    """Keep vm-00210's full priority stream per clip, taking its first four grids."""
    expected = np.empty((len(DRAWS), *GRID), np.uint8)
    for d in DRAWS:
        for r, seed in enumerate(S.T.RECORDINGS):
            for j, p in enumerate(S.T.UNSEEN):
                rng = np.random.default_rng([225, seed, p, d])
                order = rng.random((128, 12, 16))[:, :4].argsort(axis=-1, kind="stable")
                # Destination order[i] receives the pair from order[i+1].
                np.put_along_axis(expected[d, r, j], order, np.roll(order, -1, axis=-1), axis=-1)
    return expected


def effective(hist):
    p = hist[hist > 0] / hist.sum()
    return float(np.exp(-np.dot(p, np.log(p))))


def routing(ids, gains):
    """Count both dispatched experts once per location, independent of their gains."""
    if (ids.dtype != np.uint8 or ids.max() >= 20 or (ids[..., 0] == ids[..., 1]).any()):
        raise ValueError("Expected two distinct expert IDs in [0, 19]")
    if (gains.shape != ids.shape or gains.dtype != np.float32 or not np.isfinite(gains).all()
            or (gains < 0).any() or (gains > 1).any() or (gains[..., 0] < gains[..., 1]).any()
            or not np.allclose(gains.sum(-1), 1., atol=2e-7, rtol=0)):
        raise ValueError("Expected ranked softmax weights")
    hist = np.bincount(ids.ravel(), minlength=20)
    blocks = [effective(np.bincount(ids[..., i, :, :].ravel(), minlength=20)) for i in range(4)]
    return dict(counts=hist.tolist(), effective=effective(hist), peak=float(hist.max()/hist.sum()),
                top_gain=float(gains[..., 0].mean(dtype=np.float64)), by_block_effective=blocks)


def changes(ids, source):
    """Ordered changes include rank reversals. Only the IDs move between tiles."""
    other = np.take_along_axis(ids, source[..., None], axis=-2)

    def inventory(pairs):
        # Widen before encoding the 400 possible ordered pairs.
        return np.sort(20*pairs[..., 0].astype(np.int32) + pairs[..., 1], axis=-1)

    if not np.array_equal(inventory(ids), inventory(other)):
        raise ValueError("Ordered expert-pair workload changed")
    changed = ids != other
    ordered = changed.any(-1)
    unordered = ordered & (ids != other[..., ::-1]).any(-1)
    return dict(ordered=float(ordered.mean()), unordered=float(unordered.mean()),
                top=float(changed[..., 0].mean()),
                by_block_ordered=ordered.mean((0, 1, 2, 4)).tolist(),
                by_block_unordered=unordered.mean((0, 1, 2, 4)).tolist())


def routes(path, expected):
    with np.load(path, allow_pickle=False) as record:
        ids, gains, source = (record[k] for k in ("ids", "gains", "source"))
    if (ids.shape != (*GRID, 2) or source.dtype != np.uint8 or not np.array_equal(source, expected)):
        raise ValueError(f"Wrong routing dimensions or spatial cycles at {path}")
    return routing(ids, gains), [changes(ids, source[d]) for d in DRAWS]


def summarize(folder, dense, masks, expected):
    """Each removal, including early saves, must reproduce the same frozen Dense 60k."""
    saves, draws = {}, {}
    with np.load(dense / "forecast_60000.npz", allow_pickle=False) as record:
        reference = {k: record[k][:, 3:6] for k in record.files}
    for t in SAVES:
        stats, changed = routes(folder / f"routes_{t}.npz", expected)
        with np.load(folder / f"normal_{t}.npz", allow_pickle=False) as data:
            normal = S.read(data, masks)
        with np.load(folder / f"removed_{t}.npz", allow_pickle=False) as data:
            if set(data.files) != reference.keys():
                raise ValueError(f"Different Dense fields at {folder} step {t}")
            for key, value in reference.items():
                np.testing.assert_array_equal(data[key], value, strict=True,
                                              err_msg=f"Dense mismatch {folder} step {t} {key}")
            removed = score(S.read(data, masks), masks, normal)
        by_draw = {}
        for d in DRAWS:
            with np.load(folder / f"shuffle_{t}_{d}.npz", allow_pickle=False) as data:
                trial = score(S.read(data, masks), masks, normal)
            by_draw[str(d)] = dict(**trial, changed=changed[d])
        draws[str(t)] = by_draw
        saves[str(t)] = dict(normal=dict(**score(normal, masks), routing=stats), removed=removed,
                             shuffled=S.average(list(by_draw.values())))
    per_draw = {str(d): S.average([row[str(d)] for row in draws.values()]) for d in DRAWS}
    return dict(mean=S.average(list(saves.values())), by_save=saves, by_draw=per_draw, draws_by_save=draws)


def tables(out, previous):
    masks, expected = S.masks(), sources()
    runs = {}
    summary = dict(recordings=S.T.RECORDINGS, assignments=S.T.UNSEEN, horizons=S.HORIZONS,
                   saves=SAVES, draws=DRAWS, counts=S.counts(masks), runs=runs)
    print("Eligible cases per recording", summary["counts"])
    for seed in (1, 2):
        name = f"Correct_s{seed}"
        runs[name] = run = summarize(out / name, previous / f"Dense_s{seed}", masks, expected)
        mean = run["mean"]
        print(name, "accuracy +8 +16 +32, joint, +16 crossing and nearby (%)")
        for label, row in mean.items():
            print(" ", label, S.percent([*row["accuracy"], *row["joint"], row["cross16"], row["near16"]]))
            if label != "normal":
                print("  normal minus", label, "+16 by save (pp)",
                      S.percent(s[label]["delta"][1] for s in run["by_save"].values()))
                print("  +16 delta, lost, gained (pp)", S.percent(row[k][1] for k in ("delta", "lost", "gained")))
        print("  normal minus shuffled +16 by draw (pp)", S.percent(s["delta"][1] for s in run["by_draw"].values()))
        changed = mean["shuffled"]["changed"]
        print("  changed ordered pair, unordered pair, first expert (%)",
              S.percent(changed[k] for k in ("ordered", "unordered", "top")))
        stats = mean["normal"]["routing"]
        print("  effective experts", round(stats["effective"], 2), "peak share, mean first weight (%)",
              S.percent([stats["peak"], stats["top_gain"]]))
    for label in ("removed", "shuffled"):
        passed = all(r["mean"][label]["delta"][1] >= .02 for r in runs.values())
        print("Normal beats", label, "by at least two points in both seeds", passed)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--previous", type=Path, required=True)
    tables(**vars(p.parse_args()))
