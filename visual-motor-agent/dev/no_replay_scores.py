"""Task 00273. Compare a million A ticks with and without stored Discs visits.

Times in the curve count A ticks since the shared fork. Each replay reading
precedes that visit, so the final comparison includes 24 previous visits.
Scores are percentages. Replay gains are signed differences in points.
"""
import argparse
import json
from pathlib import Path
from statistics import fmean

import numpy as np

import cross_discs
import cross_scores as C
from folio_eval import archive, decode
from recovery_scores import archived, reading
from recovery_targets import read as food_hits


SAVES = tuple(range(0, 1000001, 40000))
TESTS = ("A", "Discs")


def score_arm(folder, target):
    info = json.loads((folder/"info.json").read_text())
    times = info["saves"]
    if (info["arm"] != "QuarterLong" or info["tests"] != list(TESTS)
            or times != list(SAVES) or any(type(t) is not int for t in times)):
        raise ValueError("Unexpected no-replay arm, exams or checkpoints")
    letters, _ = C.letters(folder, "A", times, target)
    results = dict(A=letters, Discs=C.motion(folder, times))
    checkpoints = {}
    for t in times:
        pct = {k: C.percent(k, results[k][f"forecast_{t}"]) for k in TESTS}
        checkpoints[str(t)] = dict(pct=pct)
        print(folder.name, t, pct, flush=True)
    return dict(tests=list(TESTS), saves=times, results=results, checkpoints=checkpoints)


def replay_row(recovery, name, visit):
    row = recovery["arms"][name]["visits"][str(visit)]["pre"]
    if reading(row["A"], row["Discs"]) != row:
        raise ValueError(f"Inconsistent {name} scores before visit {visit}")
    return row


def trajectory(trial, recovery):
    curve = {}
    for j, tick in enumerate(SAVES):
        original = archived(trial, tick)
        replay = replay_row(recovery, "Quarter", j) if j else recovery["fork"]
        if j <= 1 and original != replay:
            raise ValueError(f"Different scores before replay at {tick}")
        a, b = original["pct"], replay["pct"]
        curve[str(tick)] = dict(QuarterLong=a, Quarter=b, replay_gain_pp={k: b[k]-a[k] for k in TESTS})
    return curve


def decision(curve, long, split):
    rows = [curve[str(t)] for t in SAVES]
    trial = [r["QuarterLong"] for r in rows]
    food = [r["Discs"] for r in trial]
    floor = food[0]-10
    minimum_a = min(r["A"] for r in trial)
    worst = min(food[1:])
    first_below = next((t for t, value in zip(SAVES, food) if not C.at_least(value, floor)), None)
    early, late = fmean(food[6:11]), fmean(food[21:26])
    first_lead = next((t for t, row in zip(SAVES, rows)
                       if C.at_least(row["replay_gain_pp"]["Discs"], 5)), None)
    gain = rows[-1]["replay_gain_pp"]["Discs"]
    late_gain = fmean(r["Quarter"]["Discs"] for r in rows[21:26])-late
    drop = -rows[-1]["replay_gain_pp"]["A"]
    endpoint = dict(QuarterLong=trial[-1], Quarter=rows[-1]["Quarter"], Long=long, Split=split)
    return dict(worst_food_pct=worst, minimum_a_pct=minimum_a, first_below=first_below,
                mean_6_10=early, mean_21_25=late,
                protective=C.at_least(worst, floor) and C.at_least(minimum_a, trial[0]["A"]-5),
                sustained=C.at_least(late, early-5), first_lead=first_lead,
                final_food_gain_pp=gain, late_food_gain_pp=late_gain, final_a_drop_pp=drop,
                added=C.at_least(gain, 5) and C.at_least(late_gain, 5) and C.at_least(5, drop),
                endpoint=endpoint)


def full(folder, tick, test):
    path = folder/f"{test}_forecast_{tick}.npz"
    with np.load(path, allow_pickle=False) as data:
        images = data["pixels"]
    prefix = (7, 128) if test == "A" else (1024,)
    if images.dtype != np.uint8 or images.shape != (*prefix, 8, 64, 64):
        raise ValueError(f"Wrong forecast format in {path}")
    return images


def check_prefix(folder, quarter, recovery):
    """The vm-00249 shared saves and all available pre-reminder images must match."""
    for k in TESTS:
        for t in (0, 240000):
            np.testing.assert_array_equal(full(folder, t, k), full(quarter/"Quarter", t, k), strict=True)
        images = full(folder, 40000, k)
        with np.load(recovery/"forecasts"/"Quarter_01_pre.npz", allow_pickle=False) as data:
            actual = images[:, :, 6] if k == "A" else images[:, 7]
            sample = images[:, 0] if k == "A" else images[0]
            np.testing.assert_array_equal(actual, data[k], strict=True)
            np.testing.assert_array_equal(sample, data[k+"_video"], strict=True)


def hits(pages, images, controls=None):
    """Return one boolean per letter cell and per individual food disc, in exam order."""
    if (pages.shape != (7, 128, 64, 64) or pages.dtype != np.uint8
            or images.shape != (1024, 64, 64) or images.dtype != np.uint8):
        raise ValueError("Expected the open +7 A and +8 Discs pixels")
    if controls is None:
        controls = C.targets()["A"][1]
    ids, _ = decode(pages, np.broadcast_to(np.arange(16), (7, 128, 16)))
    return dict(A=ids == controls["correct"], Discs=food_hits(images))


def paired(fork, endpoints):
    """The two quarter-rate methods form the pair. All four are matched to the fork."""
    if any(x.dtype != bool or x.shape != fork.shape for x in (fork, *endpoints.values())):
        raise ValueError("Expected corresponding boolean hit masks")
    a, b = endpoints["QuarterLong"], endpoints["Quarter"]
    return dict(total=fork.size, fork=int(fork.sum()),
                hits={name: int(x.sum()) for name, x in endpoints.items()},
                from_fork={name: int((fork & x).sum()) for name, x in endpoints.items()},
                both=int((a & b).sum()), without_only=int((a & ~b).sum()),
                replay_only=int((~a & b).sum()), neither=int((~a & ~b).sum()))


def comparisons(folder, long, recovery, controls, fork, endpoint):
    def standard(path, t):
        return hits(full(path, t, "A")[:, :, 6], full(path, t, "Discs")[:, 7], controls)

    initial = standard(folder, 0)
    # Long began after 240k A ticks in its parent. Both replay arms are before visit 25.
    masks = dict(QuarterLong=standard(folder, SAVES[-1]), Long=standard(long/"Long", 760000))
    for name in ("Quarter", "Split"):
        with np.load(recovery/"forecasts"/f"{name}_25_pre.npz", allow_pickle=False) as f:
            masks[name] = hits(f["A"], f["Discs"], controls)
    for name, values in [("fork", initial), *masks.items()]:
        expected = fork if name == "fork" else endpoint[name]
        if {k: 100*int(x.sum())/x.size for k, x in values.items()} != expected:
            raise ValueError(f"Individual hit counts disagree with {name} scores")
    result = {k: paired(initial[k], {name: x[k] for name, x in masks.items()}) for k in TESTS}
    records = {}
    for i, seed in enumerate(cross_discs.OPEN):
        block = slice(i*cross_discs.PER_RECORDING, (i+1)*cross_discs.PER_RECORDING)
        records[str(seed)] = paired(initial["Discs"][block],
                                    {name: x["Discs"][block] for name, x in masks.items()})
    result["Discs"]["recordings"] = records
    return result


def tables(out, quarter, long, recovery):
    folder = out/"QuarterLong"
    check_prefix(folder, quarter, recovery)
    target = C.targets()["A"]
    trial = score_arm(folder, target)
    previous = json.loads((quarter/"summary.json").read_text())["arms"]["Quarter"]
    for t in (0, 240000):
        if archived(trial, t) != archived(previous, t):
            raise ValueError(f"Changed vm-00249 scores at {t}")
    replay = json.loads((recovery/"summary.json").read_text())
    long_arm = json.loads((long/"summary.json").read_text())["arms"]["Long"]
    curve = trajectory(trial, replay)
    result = decision(curve, archived(long_arm, 760000)["pct"], replay_row(replay, "Split", 25)["pct"])
    pairs = comparisons(folder, long, recovery, target[1], curve["0"]["QuarterLong"], result["endpoint"])
    report = dict(arms=dict(QuarterLong=trial), curve=curve, paired=pairs, decision=result)
    archive(folder/"scores.json", trial, False)
    archive(out/"summary.json", report, False)
    print("Decision", result, flush=True)
    print("Matched endpoint hits", pairs, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "quarter", "long", "recovery"):
        parser.add_argument("--"+key, type=Path, required=True)
    tables(**vars(parser.parse_args()))
