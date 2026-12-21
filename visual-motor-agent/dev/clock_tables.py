"""Task 00232. Compare a sixteen-tick clock with learned and fixed input gates.

Fractions throughout. For each seed, compare Clock minus each reference at
the same saves. Draws reuse their assigned pairs across all saves and shades.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import composite_world as W
from router_tables import EARLY, LONG, SAVES, SEEDS, GROUPS, MARGIN, L, S, T, paired

REFS = ("Twenty", "Random", "Solo", "Dense")
ARMS = ("Clock", "Twenty", "Random", "Solo")
CLIPS = ("switch", "shades")


def verify_pairs(ids, gains, shape):
    T.validate(ids, gains, shape)
    if not (gains == .5).all():
        raise ValueError("Expected equal clock weights")


def training(folder, end):
    with np.load(folder / f"training_{end}.npz", allow_pickle=False) as data:
        starts, ids, gains = (data[key] for key in ("starts", "ids", "gains"))
    ticks = np.arange(end)
    if not np.array_equal(starts, ticks[ticks % W.EPISODE <= W.EPISODE-32]):
        raise ValueError("Wrong cumulative training windows")
    verify_pairs(ids, gains, (len(starts), 2))
    # A window ending at tick t trains the choice made at t-8.
    held = np.diff((starts+23)//16) == 0
    if (ids[1:][held] != ids[:-1][held]).any():
        raise ValueError("Pair changed inside a sixteen-tick block")
    parts = dict(all=starts >= 0, first=starts < 20000, later=starts >= 20000,
                 last25k=starts >= end-25000, last60k=starts >= end-60000)
    return {key: T.usage(ids[m], gains[m]) for key, m in parts.items()}


def schedule(folder, draw):
    with np.load(folder / f"schedule_{draw}.npz", allow_pickle=False) as data:
        ids, gains = data["ids"], data["gains"]
    verify_pairs(ids, gains, (4, 6, 128, 4, 2))
    if (ids != ids[:, :1]).any():
        raise ValueError("Clock changed across recolorings")
    # Match the absolute frame index at each of the four prediction origins.
    start = (W.EPISODE*np.arange(W.COPIES)[:, None] + W.STARTS).ravel()
    blocks = (start[:, None] + 8*np.arange(4))//16
    if (ids[:, 0, :, 1:] != ids[:, 0, :, :-1])[:, np.diff(blocks, axis=1) == 0].any():
        raise ValueError("Clock advanced before its sixteen-tick boundary")
    return ids, gains


def periods(by_save, end):
    def mean(endpoint):
        return S.average([by_save[str(t)] for t in L.LATE[endpoint]])
    result = dict(by_save=by_save, mean=mean(end))
    if end == LONG:
        result["early_mean"] = mean(EARLY)
    return result


def clock(folder, end, masks):
    by_draw, choices, weights = {}, [], []
    for d in S.DRAWS:
        ids, gains = schedule(folder, d)
        choices.append(ids)
        weights.append(gains)
        by_save = {}
        for tick in SAVES[end]:
            hits = L.read(folder / f"forecast_{tick}_{d}.npz", masks)
            by_save[str(tick)] = L.groups(hits, masks.eligible, GROUPS)
        by_draw[str(d)] = dict(**periods(by_save, end), routing=T.usage(ids, gains))
    mean = S.average([row["by_save"] for row in by_draw.values()])
    return dict(**periods(mean, end), by_draw=by_draw, training=training(folder, end),
                routing=T.usage(np.stack(choices), np.stack(weights)))


def references(root, end, headers):
    table = json.loads((root / "summary.json").read_text())
    if any(table[key] != value for key, value in headers.items()):
        raise ValueError(f"Different reading schedule or targets in {root}")
    result = {}
    for arm in REFS:
        for seed in SEEDS:
            key = f"{arm}_s{seed}"
            row = table["runs"][key]
            if arm == "Dense":
                result[key] = dict(mean=row["mean"])
                continue
            if set(row["by_save"]) != set(map(str, SAVES[end])):
                raise ValueError(f"Wrong save points in {key}")
            scores = periods(row["by_save"], end)
            for period in ("mean", "early_mean") if end == LONG else ("mean",):
                for group in GROUPS:
                    for metric in ("accuracy", "joint"):
                        np.testing.assert_allclose(scores[period][group][metric], row[period][group][metric],
                                                   atol=1.e-12, rtol=0)
            result[key] = scores
    return result


def comparison(runs, seed, end):
    def series(arm, group="unseen", stop=end):
        run = runs[f"{arm}_s{seed}"]
        if arm == "Dense":
            return [run["mean"][group]["accuracy"][1]]*6
        return [run["by_save"][str(t)][group]["accuracy"][1] for t in L.LATE[stop]]

    trial = runs[f"Clock_s{seed}"]
    unseen = {}
    for ref in REFS:
        baseline = series(ref)
        delta = paired(series("Clock"), baseline)
        delta["by_draw"] = [float(row["mean"]["unseen"]["accuracy"][1]-np.mean(baseline))
                            for row in trial["by_draw"].values()]
        unseen[ref] = delta
    first, growth = {}, {}
    for arm in ARMS:
        run = runs[f"{arm}_s{seed}"]
        switch = run["by_save"]["20000"]["first"]["accuracy"][1]
        first[arm] = dict(acquisition=switch-series("Dense", "first")[0],
                          change=run["mean"]["first"]["accuracy"][1]-switch)
        if end == LONG:
            first[arm]["early_change"] = run["early_mean"]["first"]["accuracy"][1]-switch
            growth[arm] = {g: paired(series(arm, g), series(arm, g, EARLY)) for g in GROUPS}
    result = dict(unseen=unseen, first=first)
    if end == LONG:
        result["growth"] = growth
    return result


def checks(comparisons):
    rows = [comparisons[str(seed)] for seed in SEEDS]
    flags = {}
    for ref in REFS:
        gains = [c["unseen"][ref]["gain"] for c in rows]
        flags[f"Clock_vs_{ref}"] = min(gains) >= MARGIN
        flags[f"{ref}_vs_Clock"] = max(gains) <= -MARGIN
    for arm in ARMS:
        first = [c["first"][arm] for c in rows]
        acquired = all(f["acquisition"] >= MARGIN for f in first)
        flags[f"{arm}_acquired"] = acquired
        flags[f"{arm}_retained"] = acquired and all(
            min(f["change"], f.get("early_change", 0)) >= -MARGIN for f in first)
    flags["primary"] = flags["Twenty_vs_Clock"]
    return flags


def clips(out):
    streams = {}
    all_ids = []
    for name in CLIPS:
        path = out / f"{name}.npz"
        row = T.clip(path)
        with np.load(path, allow_pickle=False) as data:
            ids, gains = data["ids"][23:], data["gains"][23:]
        verify_pairs(ids, gains, (477, 2))
        all_ids.append(ids)
        held = np.arange(24, 500) % 16 != 0
        if (ids[1:][held] != ids[:-1][held]).any():
            raise ValueError("Video pair changed inside a clock block")
        changed = row["within"]["changed"] + row["transition"]["changed"]
        steps = row["within"]["steps"] + row["transition"]["steps"]
        row["all"] = dict(steps=steps, changed=changed, share=changed/steps)
        streams[name] = row
    if not np.array_equal(*all_ids):
        raise ValueError("Clock differed between continuous clips")
    return streams


def report(summary):
    for seed in SEEDS:
        comp = summary["comparison"][str(seed)]
        print("Seed", seed, "mean +16 accuracy (%) first, current, unseen")
        for arm in ("Clock", *REFS):
            row = summary["runs"][f"{arm}_s{seed}"]
            print(" ", arm, S.percent(L.accuracy(row["mean"])))
            if arm in ARMS:
                values = comp["first"][arm]
                print("   First acquired, then change from switch (pp)",
                      S.percent([values[k] for k in ("acquisition", "early_change", "change") if k in values]))
            if arm == "Clock":
                print("   Effective count in training and forecast",
                      round(row["training"]["all"]["effective"], 2), round(row["routing"]["effective"], 2))
        for ref, delta in comp["unseen"].items():
            print("  Clock minus", ref, "unseen +16 (pp), mean and each save", S.percent([delta["gain"], *delta["by_save"]]))
            print("    Leaving one save out", S.percent(delta["leave_one_out"]))
            print("    By evaluation draw", S.percent(delta["by_draw"]))
    for name, row in summary["clips"].items():
        print(name, "unordered changes", row["all"], row["within"], row["transition"])
    print("Two-point criteria in both seeds", summary["checks"])


def tables(out, random, end, long_bank=None):
    if end not in SAVES or (end == LONG and long_bank is None):
        raise ValueError("Use 60000 or supply --long-bank at 480000")
    masks = S.masks()
    headers = dict(recordings=list(S.T.RECORDINGS), assignments=list(range(6)), horizons=list(S.HORIZONS),
                   draws=list(S.DRAWS), counts=S.counts(masks))

    def controls(root, stop):
        return references(root, stop, dict(**headers, end=stop, saves=list(SAVES[stop])))

    runs = controls(random, EARLY)
    if end == LONG:
        late = controls(long_bank, LONG)
        for name, early in runs.items():
            for key, scores in early.get("by_save", {}).items():
                if late[name]["by_save"][key] != scores:
                    raise ValueError(f"Changed 60k control in {name}")
            if "by_save" not in early and late[name] != early:
                raise ValueError(f"Changed frozen control in {name}")
        runs = late
    comparisons = {}
    for seed in SEEDS:
        name = f"Clock_s{seed}"
        runs[name] = clock(out / name, end, masks)
        comparisons[str(seed)] = comparison(runs, seed, end)
    summary = dict(**headers, end=end, saves=SAVES[end], runs=runs, comparison=comparisons,
                   checks=checks(comparisons), clips=clips(out))
    report(summary)
    (out / f"summary_{end}.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--random", type=Path, required=True)
    parser.add_argument("--long-bank", type=Path)
    parser.add_argument("--end", type=int, choices=L.ENDS, required=True)
    tables(**vars(parser.parse_args()))
