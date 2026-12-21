"""Task 00233. Independently recount scored pixels, contest outcomes and matched comparisons on CPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import groupby
from pathlib import Path

import numpy as np

import latest_check as L
from latest_check import K, R, S, read, require


EARLY = (0, 1000, 5000, 10000, 20000, *range(35000, 60001, 5000))
LATE = (120000, 240000, 360000, *range(395000, 420001, 5000))
SAVES = {60000: EARLY, 420000: EARLY+LATE}
MOVIES = (0, 10000, 60000, 420000)
ARMS = ("Warm", "Cold", "WarmRandom", "ColdRandom")
GROUPS = ("first", "later", "unseen")
EXAM = dict(recordings=list(R.SEEDS), assignments=list(range(6)), horizons=list(R.TIMES))


def compare(expected, actual, path):
    """Check every field, including lists of bin records, gaps and absent confirmations."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and expected.keys() == actual.keys(), (path, "Fields"))
        for key, value in expected.items():
            compare(value, actual[key], f"{path}/{key}")
    elif isinstance(expected, (list, tuple)) and expected and isinstance(expected[0], dict):
        require(len(actual) == len(expected), (path, "Row count"))
        for j, value in enumerate(expected):
            compare(value, actual[j], f"{path}/{j}")
    elif expected is None or isinstance(expected, bool):
        require(actual is expected, (path, expected, actual))
    elif np.asarray(expected).dtype.kind == "f":
        require(np.shape(actual) == np.shape(expected), (path, "Dimensions"))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1.e-12, equal_nan=False, err_msg=path)
    else:
        np.testing.assert_array_equal(actual, expected, err_msg=path)


def dominance(counts, totals, percent):
    """Follow qualifying IDs forward, starting a record when the second bin confirms it."""
    opened, spells = {}, []
    for i, (row, n) in enumerate(zip(counts, totals, strict=True)):
        for j, count in enumerate(row):
            if 100*count < percent*n:
                opened.pop(j, None)
                continue
            if j not in opened:
                opened[j] = dict(id=j, onset=i*5000, confirmed=(i+2)*5000)
            spell = opened[j]
            end = (i+1)*5000
            if end == spell["confirmed"]:
                spells.append(spell)
            spell.update(end=end, reversed_at=end+5000 if i+1 < len(counts) else None)
    first = spells[0] if spells else {}
    return dict(onset=first.get("onset"), confirmed=first.get("confirmed"),
                ids=[s["id"] for s in spells if s["onset"] == first.get("onset")],
                end_ids=[s["id"] for s in spells if s["reversed_at"] is None],
                end_shares=counts[-1]/totals[-1], reversals=sum(s["reversed_at"] is not None for s in spells),
                spells=spells)


def arrivals(ids, after, swap, winners):
    """For each replacement of the worst incumbent, find the entrant's next exit by membership."""
    lengths, longest = [], []
    still_in = wins = 0
    for j in range(20):
        entries = np.flatnonzero((swap == 2) & (ids[:, 3] == j))
        exits = np.flatnonzero((ids[:, :3] == j).any(1) & ~(after == j).any(1))
        for start, pos in zip(entries, exits.searchsorted(entries), strict=True):
            if pos == len(exits):
                still_in += 1
                stop = len(winners)
            else:
                stop = exits[pos]+1
            # Incoming challengers cannot win immediately. Outgoing incumbents can.
            success = winners[start+1:stop] == j
            lengths.append(len(success))
            wins += int(success.sum())
            longest.append(max((sum(1 for _ in run) for won, run in groupby(success) if won), default=0))
    return dict(entries=len(lengths), observed=sum(x > 0 for x in lengths), open=still_in,
                three_opportunities=sum(x >= 3 for x in lengths), won=sum(x > 0 for x in longest),
                three_in_row=sum(x >= 3 for x in longest), max_run=max(longest, default=0), wins=wins)


def streaks(active, winners, verdicts):
    cursor = changes = 0
    lead = dict(contests=0)
    for j, group in groupby(winners):
        size = sum(1 for _ in group)
        if size > lead["contests"]:
            lead = dict(id=int(j), start=int(verdicts[cursor]), end=int(verdicts[cursor+size-1]), contests=size)
        changes += int(cursor > 0)
        cursor += size
    # Age counts eligible updates since the last use, including leading and trailing gaps.
    index = np.arange(1, len(active)+1)
    idle, longest = [], dict(updates=-1)
    for j in range(20):
        last = np.maximum.accumulate(index*(active == j).any(1))
        age = index-last
        k = int(age.argmax())
        size = int(age[k])
        idle.append(size)
        if size > longest["updates"]:
            stop = k+1 if size else 0
            longest = dict(id=j, updates=size, first_update=stop-size+1, last_update=stop)
    return dict(longest_lead=lead, winner_changes=changes, idle_by_id=idle, longest_idle=longest)


def interval(start, end, use, wins, actions):
    updates, contests = int(use.sum())//3, int(wins.sum())
    require(updates > 0 and contests > 0 and actions.sum() == contests, "Empty or misaligned interval")
    swaps = contests-int(actions[0])
    return dict(start=start, end=end, updates=updates, contests=contests,
                active=use, active_share=use/updates, used=np.count_nonzero(use),
                wins=wins, win_share=wins/contests, winning_ids=np.count_nonzero(wins),
                swaps=swaps, swap_rate=swaps/contests,
                displaced=dict(best=actions[1], middle=actions[2], worst=actions[3]))


def activity(end, starts, active, origin, ids, errors, after, swap):
    # Rank only the incumbents, before the newcomer could displace one. Resolve ties by ID.
    winners = np.array([min(zip(scores[:3], team[:3], strict=True))[1]
                        for scores, team in zip(errors, ids, strict=True)])
    # The final target has zero-based index start+31 or origin+8. A bin ends at index 4999.
    n = end//5000
    update_bins, contest_bins = (starts+31)//5000, (origin+8)//5000
    uses = np.bincount((20*update_bins[:, None]+active).ravel(), minlength=20*n).reshape(n, 20)
    wins = np.bincount(20*contest_bins+winners, minlength=20*n).reshape(n, 20)
    actions = np.bincount(4*contest_bins+swap+1, minlength=4*n).reshape(n, 4)
    bins = [interval(i*5000, (i+1)*5000, uses[i], wins[i], actions[i]) for i in range(n)]
    return dict(all=interval(0, end, uses.sum(0), wins.sum(0), actions.sum(0)), bins=bins,
                dominance=dominance(wins, wins.sum(1), 90), core=dominance(uses, uses.sum(1)//3, 95),
                entrants=arrivals(ids, after, swap, winners), **streaks(active, winners, origin+9))


def contests(folder, end):
    with np.load(folder / "calibration.npz") as f:
        errors = f["errors"]
        order = sorted(range(20), key=lambda j: (errors[j], j))
        initial = [order[0], order[1], order[-1]]
        np.testing.assert_array_equal(f["selected"], initial)
    with np.load(folder / f"training_{end}.npz") as f:
        starts, active = f["starts"], f["ids"]
    with np.load(folder / f"contests_{end}.npz") as f:
        origins, ids, scores, after, swap = (f[k] for k in ("origin", "ids", "errors", "after", "swap"))
    # Use the last completed verdict at each checkpoint, independently of the saved team labels.
    teams = {"0": initial}
    np.testing.assert_array_equal(active[0], initial)
    for tick in SAVES[end][1:]:
        last = (origins+9).searchsorted(tick, side="right")-1
        team = after[last]
        np.testing.assert_array_equal(team, active[(starts+32).searchsorted(tick, side="right")-1])
        teams[str(tick)] = team.tolist()
    results = activity(end, starts, active, origins, ids, scores, after, swap)
    return dict(teams=teams, calibration=dict(errors=errors, selected=initial), activity=results), swap >= 0


def denominators(clips):
    """Independently count visibility, single-tile crossings and nearby targets from the trajectories."""
    counts = dict(accuracy=[], joint=[], cross16=[], near16=[])
    for exam, _, eligible, *_ in clips[::6]:
        counts["accuracy"].append(eligible.sum((0, 2)).tolist())
        counts["joint"].append(eligible.all(-1).sum(0).tolist())
        times = R.E[:, None], R.T[:, None]+[-4, 0]
        xy = exam.xy[times]
        cells = xy[..., 0]//16 + 4*(xy[..., 1]//16)
        alone = (cells[..., None] == cells[..., None, :]).sum(-1) == 1
        clear = alone & (exam.visible[times] == 1)
        crossed = (cells[:, 0] != cells[:, 1]) & clear.all(1)
        delta = xy[:, 1, :, None]-xy[:, 1, None, :]
        close = ((delta**2).sum(-1) <= 256) & ~np.eye(3, dtype=bool)
        near = clear[:, 1] & (close & clear[:, 1, None]).any(-1)
        counts["cross16"].append(int((eligible[:, 1] & crossed).sum()))
        counts["near16"].append(int((eligible[:, 1] & near).sum()))
    return counts


def baseline(previous, seed):
    dense = previous / f"Dense_s{seed}"
    digest = K.reference(previous, dense, False)
    clips = R.recordings(dense)
    _, scores = L.recount(dense / "forecast_60000.npz", clips)
    return digest, denominators(clips), dict(mean={g: scores[g] for g in GROUPS})


def forecasts(folder, seed, end, clips, digest, teams):
    for stop, ticks in ((60000, EARLY), (420000, LATE)):
        if stop > end:
            continue
        info = read(folder / f"verify_{stop}.json")
        expected = dict(**EXAM, run=folder.name, ticks=list(ticks), base_sha256=digest, leaders=[stop],
                        active={str(t): teams[str(t)] for t in ticks}, starts=128, batch=768,
                        movies=[t for t in ticks if t in MOVIES and seed == 1])
        require(all(info[k] == value for k, value in expected.items()), (folder, stop, "Forecast metadata"))
    full, leaders, differences = {}, {}, {}
    for t in SAVES[end]:
        key = str(t)
        data, scores = L.recount(folder / f"forecast_{t}.npz", clips)
        full[key] = {g: scores[g] for g in GROUPS}
        if t == 0:
            first = hashlib.sha256(data["images"]).hexdigest()
        if seed == 1 and t in MOVIES:
            movie = np.load(folder / f"movie_{t}.npy", mmap_mode="r")
            require(movie.shape == (128, 32, 64, 64), (folder, t, "Movie dimensions"))
            np.testing.assert_array_equal(movie[:, [7, 15, 31]], data["images"][0, 3], strict=True)
        del data
        if t in SAVES:
            _, pair = L.recount(folder / f"leaders_{t}.npz", clips)
            leaders[key] = {g: pair[g] for g in GROUPS}
            differences[key] = {g: {m: np.subtract(pair[g][m], scores[g][m]) for m in ("accuracy", "joint")}
                                for g in GROUPS}
    result = dict(by_save=full, leaders=leaders, leader_gap=differences)
    for stop in SAVES:
        if stop <= end:
            period = [full[str(stop-5000*i)] for i in range(6)]
            result["mean" if stop == end else "early_mean"] = S.average(period)
    return result, first


def run(out, previous, arm, seed, end, digest):
    folder = out / f"{arm}_s{seed}"
    stats, switches = contests(folder, end)
    clips = R.recordings(previous / f"Dense_s{seed}")
    rates, first = forecasts(folder, seed, end, clips, digest, stats["teams"])
    return dict(**stats, **rates), first, switches


def catchup(ticks, gaps):
    good = np.flatnonzero(gaps >= -.02)
    short = np.flatnonzero(gaps < -.02)
    first = int(good[0]) if len(good) else None
    last_miss = int(short[-1]) if len(short) else -1
    return dict(by_save=dict(zip(map(str, ticks), gaps, strict=True)),
                first=ticks[first] if first is not None else None,
                sustained=ticks[last_miss+1] if last_miss+1 < len(ticks) else None,
                stayed=first is not None and last_miss < first,
                later_saves=len(ticks)-first-1 if first is not None else None)


def decisions(runs, end):
    comparisons, flags = {}, {}

    def series(arm, group="unseen", ticks=SAVES[end]):
        trial = runs[f"{arm}_s{seed}"]
        return np.array([(trial["mean"] if arm == "Dense" else trial["by_save"][str(t)])[group]["accuracy"][1]
                         for t in ticks])

    for seed in (1, 2):
        reach = {ref: {g: catchup(SAVES[end], series("Cold", g)-series(ref, g)) for g in GROUPS}
                 for ref in ("Warm", "Dense")}
        result = dict(catchup=reach)
        for stop in SAVES:
            if stop > end:
                continue
            label = "" if stop == end else "early_"
            paired = {}
            for arm in ("Warm", "Cold"):
                ticks = SAVES[stop][-6:]
                gaps = series(arm, ticks=ticks)-series(arm+"Random", ticks=ticks)
                paired[arm] = dict(gain=gaps.mean(), by_save=gaps, leave_one_out=(gaps.sum()-gaps)/5)
                flag = f"{label}{arm}_vs_{arm}Random"
                flags[flag] = flags.get(flag, True) and bool(gaps.mean() >= .02)
            result[label+"unseen"] = paired
        comparisons[str(seed)] = result
    return comparisons, flags


def check(out, previous, end):
    summary = read(out / f"summary_{end}.json")
    expected = dict(**EXAM, end=end, saves=list(SAVES[end]))
    runs, matched = {}, {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        refs = {s: pool.submit(baseline, previous, s) for s in (1, 2)}
        jobs = {}
        for s, job in refs.items():
            digest, counts, runs[f"Dense_s{s}"] = job.result()
            require(expected.setdefault("counts", counts) == counts, "Eligibility differs between seeds")
            for arm in ARMS:
                jobs[s, arm] = pool.submit(run, out, previous, arm, s, end, digest)
        for (s, arm), job in jobs.items():
            name = f"{arm}_s{s}"
            runs[name], first, switches = job.result()
            matched[name] = first, switches
            print(name, "recounted scores, wins, activity and swaps", flush=True)
    for s in (1, 2):
        for arm in ("Warm", "Cold"):
            policy, control = f"{arm}_s{s}", f"{arm}Random_s{s}"
            require(matched[policy][0] == matched[control][0], (policy, "Different zero-update forecasts"))
            np.testing.assert_array_equal(matched[policy][1], matched[control][1], err_msg="Unmatched swaps")
            compare(runs[policy]["calibration"], runs[control]["calibration"], "Paired calibration")
    comparisons, flags = decisions(runs, end)
    compare(dict(**expected, runs=runs, comparison=comparisons, checks=flags), summary, "Challenge")
    n = 8*(len(SAVES[end])+sum(t <= end for t in SAVES))
    print(f"Verified {n} challenge archives ({n*9216:,} scored frames), two Dense references, "
          "leadership, stability, entrant outcomes and matched decisions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--end", type=int, choices=SAVES, required=True)
    check(**vars(parser.parse_args()))
