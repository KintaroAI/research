"""Task 00233. Matched forecasts and actual incumbent wins for the challenge experiment.

Times are elapsed ticks. A bin (start, end] counts completed updates and contest
verdicts. Active shares use eligible updates as denominator and sum to three.
Win shares count the best incumbent before a swap and sum to one. All accuracy
gaps are fractions, with equal weights for recordings, assignments and saves.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from challenge_bank import ARMS, STEPS
from router_tables import GROUPS, L, MARGIN, S, paired


SEEDS, ENDS = (1, 2), (60000, 420000)
POLICIES = ("Warm", "Cold")
PERIODS = {end: tuple(range(end-25000, end+1, 5000)) for end in ENDS}


def rank(ids, errors, swap, after, random):
    """Rank incumbents with ties broken by smaller ID. A tie never forces a swap."""
    order = np.lexsort((ids[:, :3], errors[:, :3]))
    ranked = np.take_along_axis(ids, order, axis=1)
    scores = np.take_along_axis(errors, order, axis=1)
    if not random:
        expected = np.where(errors[:, 3] < scores[:, 0], 0, np.where(errors[:, 3] > scores[:, 2], 2, -1))
        if not np.array_equal(swap, expected):
            raise ValueError("Incorrect best or worst replacement")
    i = np.flatnonzero(swap >= 0)
    new = ranked.copy()
    new[i, swap[i]] = ids[i, 3]
    scores[i, swap[i]] = errors[i, 3]
    if not np.array_equal(after, np.take_along_axis(new, np.lexsort((new, scores)), axis=1)):
        raise ValueError("Incorrect team after a verdict")
    return ranked


def calibration(folder):
    with np.load(folder / "calibration.npz", allow_pickle=False) as data:
        errors, selected = data["errors"], data["selected"]
    if (errors.shape != (20,) or not np.isfinite(errors).all() or (errors < 0).any()
            or not np.array_equal(selected, np.argsort(errors, kind="stable")[[0, 1, -1]])):
        raise ValueError("Invalid calibration")
    return dict(errors=errors.tolist(), selected=selected.tolist())


def traces(folder, end, initial, random):
    with np.load(folder / f"training_{end}.npz", allow_pickle=False) as data:
        starts, active, losses = (data[k] for k in ("starts", "ids", "losses"))
    base = np.arange(0, end, 500)[:, None]
    if (starts.dtype != np.int64 or not np.array_equal(starts, (base+np.arange(469)).ravel())
            or active.shape != (len(starts), 3) or active.dtype != np.uint8
            or losses.shape != (*active.shape, 2) or losses.dtype != np.float32
            or not np.isfinite(losses).all() or (losses < 0).any()):
        raise ValueError("Invalid training windows or losses")
    with np.load(folder / f"contests_{end}.npz", allow_pickle=False) as data:
        origin, ids, errors, after, swap = (data[k] for k in ("origin", "ids", "errors", "after", "swap"))
    n = len(origin)
    if (origin.dtype != np.int64 or not np.array_equal(origin, (base+23+16*np.arange(30)).ravel()[1:])
            or ids.shape != (n, 4) or ids.dtype != np.uint8 or ids.max() >= 20
            or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any()
            or errors.shape != ids.shape or errors.dtype != np.float32
            or not np.isfinite(errors).all() or (errors < 0).any()
            or after.shape != (n, 3) or after.dtype != np.uint8
            or swap.shape != (n,) or swap.dtype != np.int8 or swap.min() < -1 or swap.max() > 2):
        raise ValueError("Invalid contest timings, IDs, errors or verdicts")
    ranked = rank(ids, errors, swap, after, random)
    # A verdict arrives at origin+8 on the zero-based clock. The old team gets
    # that update. Only the following eligible window uses the new team.
    teams = np.vstack((np.array(initial, np.uint8), after))
    if (not np.array_equal(ids[:, :3], teams[:-1])
            or not np.array_equal(active, teams[np.searchsorted(origin, starts+23, side="left")])):
        raise ValueError("Training team changed at the wrong window")
    return active, origin+9, ranked, ids[:, 3], swap


def runs(values):
    """Half-open index ranges for constant runs."""
    cuts = np.r_[0, np.flatnonzero(values[1:] != values[:-1])+1, len(values)]
    return cuts[:-1], cuts[1:]


def streaks(active, winners, verdict):
    lo, hi = runs(winners)
    k = np.argmax(hi-lo)
    lead = dict(id=int(winners[lo[k]]), contests=int(hi[k]-lo[k]),
                start=int(verdict[lo[k]]), end=int(verdict[hi[k]-1]))
    # Both leading and trailing idle windows count. Boundaries are one-based
    # eligible update indices, so episode gaps cannot inflate an idle spell.
    idle, gaps = [], []
    for i in range(20):
        visits = np.r_[-1, np.flatnonzero((active == i).any(1)), len(active)]
        sizes = np.diff(visits)-1
        j = np.argmax(sizes)
        idle.append(int(sizes[j]))
        gaps.append(dict(id=i, updates=idle[-1], first_update=int(visits[j]+2), last_update=int(visits[j+1])))
    return dict(longest_lead=lead, winner_changes=len(lo)-1, idle_by_id=idle, longest_idle=gaps[np.argmax(idle)])


def entrants(ranked, outsider, swap):
    """Follow each swap-2 arrival, including the verdict at which it leaves.

    In a control, the outgoing incumbent was worst but the random entrant
    need not have high error. Never pool an ID's wins across separate stays.
    """
    n = len(swap)
    stay = np.full(20, -1)
    duration = np.zeros(n, int)
    won = np.full(n, -1)
    for t, (order, new, removed) in enumerate(zip(ranked, outsider, swap, strict=True)):
        won[t] = stay[order[0]]
        if removed >= 0:
            old = order[removed]
            start = stay[old]
            if start >= 0:
                duration[start] = t-start
            stay[old] = -1
            if removed == 2:
                stay[new] = t
    unfinished = stay[stay >= 0]
    duration[unfinished] = n-1-unfinished
    lo, hi = runs(won)
    valid = won[lo] >= 0
    best = np.zeros(n, int)
    np.maximum.at(best, won[lo[valid]], (hi-lo)[valid])
    return dict(entries=int((swap == 2).sum()), observed=int((duration > 0).sum()), open=len(unfinished),
                three_opportunities=int((duration >= 3).sum()), won=int((best > 0).sum()),
                three_in_row=int((best >= 3).sum()), max_run=int(best.max()), wins=int((won >= 0).sum()))


def interval(start, end, active, winner, swap):
    use = np.bincount(active.ravel(), minlength=20)
    wins = np.bincount(winner, minlength=20)
    swaps = int((swap >= 0).sum())
    displaced = {k: int((swap == i).sum()) for i, k in enumerate(("best", "middle", "worst"))}
    return dict(start=start, end=end, updates=len(active), contests=len(winner),
                active=use.tolist(), active_share=(use/len(active)).tolist(), used=int((use > 0).sum()),
                wins=wins.tolist(), win_share=(wins/len(winner)).tolist(), winning_ids=int((wins > 0).sum()),
                swaps=swaps, swap_rate=swaps/len(swap), displaced=displaced)


def stability(bins, field, threshold):
    """A reversal is a below-threshold bin after a confirmed run for that ID."""
    shares = np.array([b[field] for b in bins])
    spells = []
    for i, high in enumerate((shares >= threshold).T):
        lo, hi = runs(high)
        for a, b in zip(lo, hi, strict=True):
            if high[a] and b-a >= 2:
                spells.append(dict(id=i, onset=bins[a]["start"], confirmed=bins[a+1]["end"],
                                   end=bins[b-1]["end"], reversed_at=bins[b]["end"] if b < len(bins) else None))
    spells.sort(key=lambda s: s["onset"])
    first = spells[0] if spells else {}
    return dict(onset=first.get("onset"), confirmed=first.get("confirmed"),
                ids=[s["id"] for s in spells if s["onset"] == first.get("onset")],
                end_ids=[s["id"] for s in spells if s["reversed_at"] is None], end_shares=shares[-1].tolist(),
                reversals=sum(s["reversed_at"] is not None for s in spells), spells=spells)


def activity(end, active, verdict, ranked, outsider, swap):
    winners = ranked[:, 0]
    bins = []
    for t in range(0, end, 5000):
        u = slice(t//500*469, (t+5000)//500*469)
        c = slice(*np.searchsorted(verdict, [t, t+5000], side="right"))
        bins.append(interval(t, t+5000, active[u], winners[c], swap[c]))
    return dict(all=interval(0, end, active, winners, swap), bins=bins,
                dominance=stability(bins, "win_share", .90), core=stability(bins, "active_share", .95),
                entrants=entrants(ranked, outsider, swap), **streaks(active, winners, verdict))


def scores(path, masks):
    return L.groups(L.read(path, masks), masks.eligible, GROUPS)


def forecasts(folder, end, masks, active):
    by_save, teams, leaders, gaps = {}, {}, {}, {}
    for t in STEPS:
        if t > end:
            break
        key = str(t)
        teams[key] = active[max(0, t//500*469-1)].tolist()
        full = by_save[key] = scores(folder / f"forecast_{t}.npz", masks)
        if t in ENDS:
            pair = leaders[key] = scores(folder / f"leaders_{t}.npz", masks)
            gaps[key] = {g: {m: np.subtract(pair[g][m], full[g][m]).tolist() for m in full[g]} for g in GROUPS}
            meta = folder / f"verify_{t}.json"
            if meta.exists():
                expected = {k: ids for k, ids in teams.items() if t == 60000 or int(k) > 60000}
                if json.loads(meta.read_text())["active"] != expected:
                    raise ValueError("Forecast teams differ from training")
    result = dict(by_save=by_save, teams=teams, leaders=leaders, leader_gap=gaps)
    for stop in ENDS:
        if stop <= end:
            result["mean" if end == stop else "early_mean"] = S.average([by_save[str(t)] for t in PERIODS[stop]])
    return result


def catchup(ticks, gaps):
    """Within two points from below or already ahead, evaluated only at saves."""
    good = np.asarray(gaps) >= -MARGIN
    first = next((i for i, ok in enumerate(good) if ok), None)
    sustained = next((t for i, t in enumerate(ticks) if good[i:].all()), None)
    return dict(by_save=dict(zip(map(str, ticks), gaps, strict=True)),
                first=ticks[first] if first is not None else None, sustained=sustained,
                stayed=first is not None and bool(good[first:].all()),
                later_saves=len(ticks)-first-1 if first is not None else None)


def comparison(results, seed, end):
    def series(arm, ticks, group="unseen"):
        run = results[f"{arm}_s{seed}"]
        return [(run["mean"] if arm == "Dense" else run["by_save"][str(t)])[group]["accuracy"][1]
                for t in ticks]

    ticks = [t for t in STEPS if t <= end]
    reach = {}
    for ref in ("Warm", "Dense"):
        reach[ref] = {}
        for group in GROUPS:
            gaps = np.subtract(series("Cold", ticks, group), series(ref, ticks, group)).tolist()
            reach[ref][group] = catchup(ticks, gaps)
    result = dict(catchup=reach)
    for stop, saves in PERIODS.items():
        if stop <= end:
            result["unseen" if end == stop else "early_unseen"] = {
                arm: paired(series(arm, saves), series(arm+"Random", saves)) for arm in POLICIES}
    return result


def checks(comparisons, end):
    flags = {}
    for prefix in (("", "early_") if end == 420000 else ("",)):
        for arm in POLICIES:
            gains = [comparisons[str(seed)][prefix+"unseen"][arm]["gain"] for seed in SEEDS]
            flags[f"{prefix}{arm}_vs_{arm}Random"] = min(gains) >= MARGIN
    return flags


def report(summary):
    for seed in SEEDS:
        print("Seed", seed, "mean +16 percentages, first, current and unseen")
        for arm in ("Dense", *ARMS):
            row = summary["runs"][f"{arm}_s{seed}"]
            print(" ", arm, S.percent(L.accuracy(row["mean"])))
            if arm != "Dense":
                stats = row["activity"]
                print("   Swaps, contests, IDs used", *(stats["all"][k] for k in ("swaps", "contests", "used")))
                print("   First confirmed dominance and stable core", stats["dominance"]["confirmed"],
                      stats["core"]["confirmed"])
                print("   Arrivals replacing the worst incumbent", stats["entrants"])
        comp = summary["comparison"][str(seed)]
        for arm, delta in comp["unseen"].items():
            print(" ", arm, "minus random control (pp), mean and saves", S.percent([delta["gain"], *delta["by_save"]]))
            print("   Leaving one save out", S.percent(delta["leave_one_out"]))
        for ref, groups in comp["catchup"].items():
            row = groups["unseen"]
            print("  Cold within two points of", ref, "at unseen +16, first and sustained", row["first"], row["sustained"])
    print("Two-point test in both seeds", summary["checks"])


def tables(out, previous, end):
    masks = S.masks()
    results, comparisons = {}, {}
    for seed in SEEDS:
        dense = f"Dense_s{seed}"
        results[dense] = dict(mean=scores(previous / dense / "forecast_60000.npz", masks))
        timing = {}
        for arm in ARMS:
            name = f"{arm}_s{seed}"
            folder = out / name
            init = calibration(folder)
            data = traces(folder, end, init["selected"], arm.endswith("Random"))
            timing[arm] = data[-1] >= 0
            row = forecasts(folder, end, masks, data[0])
            results[name] = dict(**row, calibration=init, activity=activity(end, *data))
        for arm in POLICIES:
            policy, control = (results[f"{a}_s{seed}"] for a in (arm, arm+"Random"))
            if (not np.array_equal(timing[arm], timing[arm+"Random"])
                    or policy["calibration"] != control["calibration"]
                    or policy["by_save"]["0"] != control["by_save"]["0"]):
                raise ValueError(f"Unmatched {arm} control for seed {seed}")
        comparisons[str(seed)] = comparison(results, seed, end)
    summary = dict(end=end, saves=[t for t in STEPS if t <= end], recordings=list(S.T.RECORDINGS),
                   assignments=list(range(6)), horizons=list(S.HORIZONS), counts=S.counts(masks),
                   runs=results, comparison=comparisons, checks=checks(comparisons, end))
    report(summary)
    (out / f"summary_{end}.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--end", type=int, choices=ENDS, required=True)
    tables(**vars(parser.parse_args()))
