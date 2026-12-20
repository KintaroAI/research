"""Task 00229. Compare whole-scene routing with a single trainable Transformer.

Use the vm-00212 visibility masks and group rates. Scores and differences
are fractions, with equal weight for recordings, assignments and late saves.
A dispatch counts once for each selected expert regardless of its mixing weight.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import latest_tables as L
from latest_tables import C, S


ARMS = ("Solo", "Twenty")
REFERENCES = ("Solo", "Dense", "Latest")
LATE = L.LATE[60000]
SAVES = (20000, *LATE)
GROUPS = {g: L.GROUPS[g] for g in L.COMPARISONS}
MARGIN = .02


def validate(ids, gains, shape):
    if (ids.shape != shape or ids.dtype.kind not in "iu" or ids.min() < 0
            or ids.max() >= (20 if shape[-1] == 2 else 1)
            or (shape[-1] == 2 and (ids[..., 0] == ids[..., 1]).any())):
        raise ValueError("Expected distinct valid predictor IDs")
    if (gains.shape != shape or gains.dtype != np.float32 or not np.isfinite(gains).all()
            or (gains < 0).any() or (gains > 1).any() or (gains[..., 0] < gains[..., -1]).any()
            or not np.allclose(gains.sum(-1), 1., rtol=0, atol=2e-7)):
        raise ValueError("Expected ranked softmax weights")


def usage(ids, gains):
    """Effective count is exp(entropy) of the selection frequencies, as in vm-00211."""
    hist = np.bincount(ids.ravel(), minlength=20)
    return dict(counts=hist.tolist(), used=int(np.count_nonzero(hist)), effective=C.effective(hist),
                peak=float(hist.max()/hist.sum()), top_gain=float(gains[..., 0].mean(dtype=np.float64)))


def training(path, k):
    with np.load(path, allow_pickle=False) as data:
        starts, ids, gains = (data[key] for key in ("starts", "ids", "gains"))
    expected = np.arange(60000)
    expected = expected[expected % 500 <= 468]
    if not np.array_equal(starts, expected):
        raise ValueError("Expected the latest window once per eligible tick")
    validate(ids, gains, (len(starts), k))
    first = starts < 20000
    return dict(all=usage(ids, gains), first=usage(ids[first], gains[first]),
                later=usage(ids[~first], gains[~first]))


def evaluation(ids, gains):
    """The first block sees matched real motion across all six recolorings."""
    observed = ids[..., 0, :]
    pairs = np.sort(observed, axis=-1)
    a, b = np.triu_indices(6, 1)
    changed = (pairs[:, a] != pairs[:, b]).any(-1)
    return dict(**usage(ids, gains), first_block=usage(observed, gains[..., 0, :]),
                recolored_change=float(changed.mean()))


def clip(path):
    with np.load(path, allow_pickle=False) as data:
        ids, gains = data["ids"], data["gains"]
    if (ids[:23] != -1).any() or (gains[:23] != 0).any():
        raise ValueError("Unexpected selections during warm-up")
    validate(ids[23:], gains[23:], (477, 2))
    pairs = np.sort(ids[23:], axis=-1)
    changed = (pairs[1:] != pairs[:-1]).any(-1)
    # The two histories together cover 25 frames, ending at this zero-based tick.
    within = np.arange(24, 500) % 125 >= 24

    def stats(mask):
        return dict(steps=int(mask.sum()), changed=int(changed[mask].sum()), share=float(changed[mask].mean()))

    return dict(within=stats(within), transition=stats(~within), usage=usage(ids[23:], gains[23:]))


def sources():
    """Fixed destination-to-source cycles across starts, separately for each recording and assignment."""
    source = np.empty((4, 4, 6, 128), np.uint8)
    for d in S.DRAWS:
        for i, recording in enumerate(S.T.RECORDINGS):
            for p in range(6):
                order = np.random.default_rng([229, recording, p, d]).permutation(128)
                source[d, i, p, order] = np.roll(order, -1)
    return source


def shuffle(folder, masks, ids, normal):
    source = np.load(folder / "source.npy", allow_pickle=False)
    if not np.array_equal(source, sources()):
        raise ValueError("Wrong reassignment cycles")
    pairs = np.sort(ids, axis=-1)
    draws = {}
    for d in S.DRAWS:
        # Each start receives one entire sequence. Ignore exchanges of rank.
        other = np.take_along_axis(pairs, source[d, ..., None, None], axis=2)
        changed = (pairs != other).any(-1)
        hits = L.read(folder / f"shuffle_60000_{d}.npz", masks)
        groups = L.groups(hits, masks.eligible, GROUPS)
        for g, part in GROUPS.items():
            row = groups[g]
            row["changed"] = float(changed[:, part].mean())
            row["delta"] = (np.array(normal[g]["accuracy"]) - row["accuracy"]).tolist()
        draws[str(d)] = groups
    return dict(by_draw=draws, mean=S.average(list(draws.values())))


def forecasts(folder, arm, masks, dense):
    by_save, routing = {}, {}
    k = 2 if arm == "Twenty" else 1
    for t in SAVES:
        hit = L.read(folder / f"forecast_{t}.npz", masks)
        by_save[str(t)] = L.groups(hit, masks.eligible, GROUPS)
        if t == 20000:
            switch = hit[:, 0, :, 1]
        if arm in ARMS:
            with np.load(folder / f"routes_{t}.npz", allow_pickle=False) as data:
                ids, gains = data["ids"], data["gains"]
            validate(ids, gains, (4, 6, 128, 4, k))
            if arm == "Twenty":
                routing[str(t)] = evaluation(ids, gains)
    mean = S.average([by_save[str(t)] for t in LATE])
    result = dict(by_save=by_save, mean=mean)
    if arm in ARMS:
        result["turnover"] = L.turnover(switch, hit[:, 0, :, 1], dense[:, 0, :, 1], masks.eligible[:, :, 1])
        train = training(folder / "training.npz", k)
        if arm == "Twenty":
            result.update(training=train, routing=routing,
                          shuffle=shuffle(folder, masks, ids, by_save["60000"]))
    return result


def comparison(runs, seed):
    """Late matched differences in +16 unseen accuracy, then the first-assignment check."""
    def value(arm, tick, group):
        run = runs[f"{arm}_s{seed}"]
        row = run["mean"] if arm == "Dense" else run["by_save"][str(tick)]
        return row[group]["accuracy"][1]

    unseen = {}
    for ref in REFERENCES:
        delta = np.array([value("Twenty", t, "unseen") - value(ref, t, "unseen") for t in LATE])
        unseen[ref] = dict(gain=float(delta.mean()), by_save=delta.tolist(),
                           leave_one_out=[float(np.delete(delta, i).mean()) for i in range(len(delta))])
    first = {}
    for arm in ARMS:
        switch = value(arm, 20000, "first")
        first[arm] = dict(acquisition=switch-value("Dense", 60000, "first"),
                          change=runs[f"{arm}_s{seed}"]["mean"]["first"]["accuracy"][1]-switch)
    return dict(unseen=unseen, first=first)


def checks(summary):
    comparisons = [summary["comparison"][s] for s in ("1", "2")]
    result = {f"vs_{ref}": all(c["unseen"][ref]["gain"] >= MARGIN for c in comparisons)
              for ref in ("Solo", "Dense")}
    result["primary"] = result["vs_Solo"] and result["vs_Dense"]
    for arm in ARMS:
        rows = [c["first"][arm] for c in comparisons]
        acquired = all(row["acquisition"] >= MARGIN for row in rows)
        result[f"{arm}_acquired"] = acquired
        result[f"{arm}_retained"] = acquired and all(row["change"] >= -MARGIN for row in rows)
    result["routing"] = all(summary["runs"][f"Twenty_s{s}"]["shuffle"]["mean"]["unseen"]["delta"][1]
                            >= MARGIN for s in (1, 2))
    return result


def report(seed, runs, comparison):
    print("Seed", seed, "mean +16 accuracy (%), first, later and unseen")
    for arm in (*REFERENCES, "Twenty"):
        print(" ", arm, S.percent(L.accuracy(runs[f"{arm}_s{seed}"]["mean"])))
    print("  Twenty minus reference on unseen +16 (pp), mean and each save from 35k to 60k")
    for arm, row in comparison["unseen"].items():
        print(" ", arm, S.percent([row["gain"], *row["by_save"]]))
    print("  First assignment +16 (pp), 20k minus Dense and late mean minus 20k")
    for arm, row in comparison["first"].items():
        print(" ", arm, S.percent([row["acquisition"], row["change"]]))
    twenty = runs[f"Twenty_s{seed}"]
    for label, row in (("training", twenty["training"]["all"]), ("60k", twenty["routing"]["60000"])):
        print(" ", label, "effective", round(row["effective"], 2), "peak share and top weight (%)",
              S.percent([row["peak"], row["top_gain"]]), "dispatches", row["counts"])
    trial = twenty["shuffle"]["mean"]["unseen"]
    print("  At 60k unseen +16 minus shuffled (pp) and pairs changed (%)",
          S.percent([trial["delta"][1], trial["changed"]]))


def tables(out, previous, latest):
    masks = S.masks()
    runs, paired = {}, {}
    summary = dict(recordings=S.T.RECORDINGS, assignments=list(range(6)), horizons=S.HORIZONS,
                   saves=SAVES, draws=S.DRAWS, counts=S.counts(masks), runs=runs, comparison=paired)
    for seed in (1, 2):
        name = f"Dense_s{seed}"
        dense = L.read(previous / name / "forecast_60000.npz", masks)
        runs[name] = dict(mean=L.groups(dense, masks.eligible, GROUPS))
        for arm in ("Latest", *ARMS):
            name = f"{arm}_s{seed}"
            root = latest if arm == "Latest" else out
            runs[name] = forecasts(root / name, arm, masks, dense)
        paired[str(seed)] = comparison(runs, seed)
        report(seed, runs, paired[str(seed)])
    summary["clips"] = {name: clip(out / f"{name}.npz") for name in ("switch", "shades")}
    summary["checks"] = checks(summary)
    for name, row in summary["clips"].items():
        print(name, "unordered pair changes", row["within"], row["transition"])
    print("Two-point criteria in both seeds", summary["checks"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "previous", "latest"):
        parser.add_argument("--"+name, type=Path, required=True)
    tables(**vars(parser.parse_args()))
