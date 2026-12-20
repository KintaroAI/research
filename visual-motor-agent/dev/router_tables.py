"""Tasks 00230–00231. Does learning the gate help, and does more training help?

All rates and deltas are fractions. Dense is fixed at its original 60k.
For the continuation, pair the six late saves in chronological order with
the six early saves. Training counts include the archived 60k prefix once.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import twenty_tables as T
from twenty_tables import GROUPS, L, MARGIN, S

EARLY, LONG = L.ENDS
SAVES = {EARLY: T.SAVES, LONG: (*T.SAVES, 120000, 240000, 360000, *L.LATE[LONG])}
ROUTED = ("Twenty", "Random")
ARMS = ("Solo", *ROUTED)
SEEDS = (1, 2)


def windows(folder, start, end, k):
    with np.load(folder / "training.npz", allow_pickle=False) as data:
        starts, ids, gains = (data[key] for key in ("starts", "ids", "gains"))
    expected = np.arange(start, end)
    if not np.array_equal(starts, expected[expected % 500 <= 468]):
        raise ValueError(f"Wrong training windows in {folder}")
    T.validate(ids, gains, (len(starts), k))
    return starts, ids, gains


def training(prefix, suffix, end, k):
    data = windows(prefix, 0, EARLY, k)
    if end == LONG:
        tail = windows(suffix, EARLY, end, k)
        data = tuple(np.concatenate(pair) for pair in zip(data, tail, strict=True))
    starts, ids, gains = data
    if k == 1:
        return None, None
    sections = dict(all=starts >= 0, first=starts < 20000, later=starts >= 20000,
                    last60k=starts >= end-60000, last25k=starts >= end-25000)
    if end == LONG:
        sections.update(prefix=starts < EARLY, suffix=starts >= EARLY)
    return {key: T.usage(ids[m], gains[m]) for key, m in sections.items()}, (ids[0], gains[0])


def shuffled(folder, end, masks, ids, normal):
    """Move ranked four-block schedules without counting exchanges of rank as changes."""
    if end == EARLY:
        return T.shuffle(folder, masks, ids, normal)
    source = np.load(folder / "source.npy", allow_pickle=False)
    if not np.array_equal(source, T.sources()):
        raise ValueError("Wrong reassignment cycles")
    pairs = np.sort(ids, axis=-1)
    draws = {}
    for draw in S.DRAWS:
        other = np.take_along_axis(pairs, source[draw, ..., None, None], axis=2)
        changed = (pairs != other).any(-1)
        hits = L.read(folder / f"shuffle_{end}_{draw}.npz", masks)
        scores = L.groups(hits, masks.eligible, GROUPS)
        for g, part in GROUPS.items():
            scores[g]["changed"] = float(changed[:, part].mean())
            scores[g]["delta"] = np.subtract(normal[g]["accuracy"], scores[g]["accuracy"]).tolist()
        draws[str(draw)] = scores
    return dict(by_draw=draws, mean=S.average(list(draws.values())))


def forecasts(prefix, suffix, arm, end, masks, dense):
    """Re-read the saved hits for every period, always anchoring retention at 20k."""
    by_save, routing = {}, {}
    result = dict(by_save=by_save)
    k = 2 if arm in ROUTED else 1
    first_choice = frozen = None
    if arm in ARMS:
        stats, first_choice = training(prefix, suffix, end, k)
        if arm in ROUTED:
            result.update(training=stats, routing=routing)
    for tick in SAVES[end]:
        folder = prefix if tick <= EARLY else suffix
        key = str(tick)
        hit = L.read(folder / f"forecast_{tick}.npz", masks)
        by_save[key] = L.groups(hit, masks.eligible, GROUPS)
        if tick == 20000:
            switch = hit[:, 0, :, 1]
        if arm in ARMS:
            with np.load(folder / f"routes_{tick}.npz", allow_pickle=False) as data:
                ids, gains = data["ids"], data["gains"]
            T.validate(ids, gains, (4, 6, 128, 4, k))
            if arm in ROUTED:
                routing[key] = T.evaluation(ids, gains)
            if arm == "Random":
                # The first block alone has identical inputs at every checkpoint.
                observed = ids[..., 0, :], gains[..., 0, :]
                if frozen is not None and not all(np.array_equal(a, b) for a, b in zip(frozen, observed)):
                    raise ValueError("Frozen gate changed its first-block choices or gains")
                frozen = observed
        if tick in L.ENDS:
            tag = "" if tick == end else "early_"
            result[tag+"mean"] = S.average([by_save[str(t)] for t in L.LATE[tick]])
            result[tag+"turnover"] = L.turnover(switch, hit[:, 0, :, 1], dense[:, 0, :, 1], masks.eligible[:, :, 1])
            if arm in ROUTED:
                result[tag+"shuffle"] = shuffled(folder, tick, masks, ids, by_save[key])
    return result, first_choice


def paired(a, b):
    """Compare matching checkpoint vectors before any rounding."""
    delta = np.subtract(a, b)
    if delta.shape != (6,):
        raise ValueError("Expected six paired saves")
    return dict(gain=float(delta.mean()), by_save=delta.tolist(),
                leave_one_out=[float(np.delete(delta, i).mean()) for i in range(len(delta))])


def comparison(runs, seed, end):
    arms = (*ARMS, "Latest") if end == LONG else ARMS

    def series(arm, g="unseen", stop=end):
        run = runs[f"{arm}_s{seed}"]
        if arm == "Dense":
            return [run["mean"][g]["accuracy"][1]]*6
        return [run["by_save"][str(t)][g]["accuracy"][1] for t in L.LATE[stop]]

    def differences(arm):
        return {ref: paired(series(arm), series(ref)) for ref in (*arms, "Dense") if ref != arm}

    first, growth = {}, {}
    for arm in arms:
        run = runs[f"{arm}_s{seed}"]
        switch = run["by_save"]["20000"]["first"]["accuracy"][1]
        first[arm] = dict(acquisition=switch-series("Dense", "first")[0],
                          change=run["mean"]["first"]["accuracy"][1]-switch)
        if end == LONG:
            first[arm]["early_change"] = run["early_mean"]["first"]["accuracy"][1]-switch
            growth[arm] = {g: paired(series(arm, g), series(arm, g, EARLY)) for g in GROUPS}
    result = dict(unseen=differences("Twenty"), random_unseen=differences("Random"), first=first)
    if end == LONG:
        result["growth"] = growth
    return result


def checks(summary):
    rows = [summary["comparison"][str(seed)] for seed in SEEDS]
    flags = {}
    for arm, key in (("Twenty", "unseen"), ("Random", "random_unseen")):
        for ref in rows[0][key]:
            flags[f"{arm}_vs_{ref}"] = all(r[key][ref]["gain"] >= MARGIN for r in rows)
        flags[f"{arm}_routing"] = all(
            summary["runs"][f"{arm}_s{s}"]["shuffle"]["mean"]["unseen"]["delta"][1] >= MARGIN
            for s in SEEDS)
    for arm in rows[0]["first"]:
        first = [r["first"][arm] for r in rows]
        acquired = all(f["acquisition"] >= MARGIN for f in first)
        flags[f"{arm}_acquired"] = acquired
        flags[f"{arm}_retained"] = acquired and all(
            min(f["change"], f.get("early_change", 0)) >= -MARGIN for f in first)
        if summary["end"] == LONG:
            flags[f"{arm}_improved"] = all(r["growth"][arm]["unseen"]["gain"] >= MARGIN for r in rows)
    flags["primary"] = flags["Twenty_improved" if summary["end"] == LONG else "Twenty_vs_Random"]
    return flags


def clips(out, twenty, random, end):
    early, late = {}, {}
    for arm, root in (("Twenty", twenty), ("Random", random)):
        early[arm], late[arm] = {}, {}
        for name in ("switch", "shades"):
            path = root / f"{name}.npz"
            early[arm][name] = T.clip(path)
            with np.load(path, allow_pickle=False) as data, np.load(twenty / f"{name}.npz", allow_pickle=False) as ref:
                np.testing.assert_array_equal(data["frames"], ref["frames"], strict=True)
                if end == LONG:
                    other = out / f"{arm}_{name}.npz"
                    late[arm][name] = T.clip(other)
                    with np.load(other, allow_pickle=False) as new:
                        for key in (("frames", "ids", "gains") if arm == "Random" else ("frames",)):
                            np.testing.assert_array_equal(new[key], data[key], strict=True)
    return dict(clips=late, early_clips=early) if end == LONG else dict(clips=early)


def report(summary):
    end = summary["end"]
    for seed in SEEDS:
        comp = summary["comparison"][str(seed)]
        print("Seed", seed, "mean +16 accuracy (%) first, current, unseen")
        for arm in ("Dense", *comp["first"]):
            run = summary["runs"][f"{arm}_s{seed}"]
            print(" ", arm, S.percent(L.accuracy(run["mean"])))
            if arm == "Dense":
                continue
            first = comp["first"][arm]
            values = [first[k] for k in ("acquisition", "early_change", "change") if k in first]
            print("    First 20k minus Dense, then changes from 20k (pp)", S.percent(values))
            if end == LONG:
                print("    Growth (pp)", S.percent([comp["growth"][arm][g]["gain"] for g in GROUPS]))
            if arm in ROUTED:
                for label, row in (("Entire training", run["training"]["all"]),
                                   ("Last 25k", run["training"]["last25k"]),
                                   ("Forecast", run["routing"][str(end)])):
                    print("   ", label, "effective", round(row["effective"], 2),
                          "peak share and top weight (%)", S.percent([row["peak"], row["top_gain"]]))
                trial = run["shuffle"]["mean"]["unseen"]
                print("    +16 minus shuffle (pp), changed pairs (%)", S.percent([trial["delta"][1], trial["changed"]]))
        for arm, key in (("Twenty", "unseen"), ("Random", "random_unseen")):
            for ref, row in comp[key].items():
                print(" ", arm, "minus", ref, "unseen +16 (pp), mean and each save",
                      S.percent([row["gain"], *row["by_save"]]))
    for period in ("early_clips", "clips"):
        for arm, streams in summary.get(period, {}).items():
            for name, row in streams.items():
                print(period, arm, name, "unordered pair changes", row["within"], row["transition"])
    print("Two-point criteria in both seeds", summary["checks"])


def tables(out, twenty, previous, end, random=None, latest=None):
    if end not in SAVES or (end == LONG and (random is None or latest is None)):
        raise ValueError("Use 60000 or supply both --random and --latest for 480000")
    random = out if end == EARLY else random
    prefixes = dict(Solo=twenty, Twenty=twenty, Random=random)
    if end == LONG:
        prefixes["Latest"] = latest
    masks = S.masks()
    runs, comparisons = {}, {}
    summary = dict(end=end, recordings=S.T.RECORDINGS, assignments=list(range(6)), horizons=S.HORIZONS,
                   saves=SAVES[end], draws=S.DRAWS, counts=S.counts(masks), runs=runs, comparison=comparisons)
    for seed in SEEDS:
        name = f"Dense_s{seed}"
        dense = L.read(previous / name / "forecast_60000.npz", masks)
        runs[name] = dict(mean=L.groups(dense, masks.eligible, GROUPS))
        samples = {}
        for arm, root in prefixes.items():
            name = f"{arm}_s{seed}"
            suffix = latest if arm == "Latest" else out
            runs[name], samples[arm] = forecasts(root / name, suffix / name, arm, end, masks, dense)
        if not all(np.array_equal(a, b) for a, b in zip(samples["Twenty"], samples["Random"])):
            raise ValueError("Expected identical initial gate choices and weights")
        comparisons[str(seed)] = comparison(runs, seed, end)
    summary.update(clips(out, twenty, random, end))
    summary["checks"] = checks(summary)
    report(summary)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "twenty", "previous", "random", "latest"):
        parser.add_argument("--"+key, type=Path, required=key in ("out", "twenty", "previous"))
    parser.add_argument("--end", type=int, choices=L.ENDS, required=True)
    tables(**vars(parser.parse_args()))
