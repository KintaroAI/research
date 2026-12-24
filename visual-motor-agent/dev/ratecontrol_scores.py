"""Task 00419. Paired world exits, time away from practice and parameter displacement."""
import argparse
import json
from pathlib import Path

import numpy as np

from folio_eval import archive, decode
from priming_audit import require
from ratecontrol import ARMS, END, K, RATES, SAVES, WIDTH
from salience_displacement import displacement
from shift_scores import targets
from tencontest_eval import TOTALS

WORLDS = ("Discs", "A", "Breakout")
LATE = (984000, 990000, 996000)
FIRST = (48000, 54000, 60000)


def phase_scores(probes, ends):
    """Match all three world exits within a cycle, then look just before return."""
    def average(times):
        return {k: 100*sum(probes[str(t)]["Full"]["counts"][k]["hits"] for t in times)
                / (len(times)*n) for k, n in TOTALS.items()}

    after, before = {}, {}
    for w, delta in zip(WORLDS, (-4000, -2000, 0), strict=True):
        visits = [end+delta for end in ends]
        after[w] = average(visits)
        if all(str(t+4000) in probes for t in visits):
            before[w] = average([t+4000 for t in visits])
    return dict(ends=list(ends), after=after, before=before,
                drop=after["A"]["A"]-after["Breakout"]["A"])


def traits(probes):
    late = phase_scores(probes, LATE)
    baseline = probes["4000"]
    source = max(baseline[mode]["counts"]["ball"]["hits"] for mode in ("Full", "Copy"))
    hits = [probes[str(t)]["Full"]["counts"]["ball"]["hits"] for t in LATE[1:]]
    passed = [100*(ball-source) >= 10*TOTALS["ball"] for ball in hits]
    kept = min(late["after"]["Breakout"]["A"], late["before"]["A"]["A"]) >= 80.
    return dict(late=late, first=phase_scores(probes, FIRST), retained=kept,
                ball_floor=100*source/TOTALS["ball"]+10, ball_hits=hits,
                ball_pass=passed, acquired=all(passed), joint=all(passed) and kept)


def compare(trials):
    a, b = (trials[m]["late"] for m in ARMS)
    diff = a["after"]["Breakout"]["A"]-b["after"]["Breakout"]["A"]
    advantage = b["drop"]-a["drop"]
    before = a["before"]["A"]["A"]-b["before"]["A"]["A"]
    winner = None
    for name, sign in zip(ARMS, (1, -1), strict=True):
        if sign*diff >= 5 and sign*advantage > 0 and sign*before > 0:
            winner = name
    return dict(retention_winner=winner, random_minus_dense=diff,
                dense_minus_random_drop=advantage, random_minus_dense_before=before)


def movement(folder):
    """Net endpoint distance as a percentage of the earlier vector's length."""
    visits = {str(t): displacement(folder, t-2000, t)
              for t in (6000, *FIRST, 240000, 480000, 720000, 960000, *LATE)}
    return dict(visits=visits, first_500=displacement(folder, 4000, 4500),
                first_visit=visits["6000"], late_mean=sum(visits[str(t)] for t in LATE)/3,
                full_run=displacement(folder, 0, END))


def calibration(moves):
    ratios = {key: moves["Dense"][key]/moves["Random"][key]
              for key in ("first_500", "first_visit", "late_mean", "full_run")}
    return dict(dense_over_random=ratios, similar=.8 <= ratios["first_visit"] <= 1.2)


def timings(folder, ages, truth):
    """Re-read every glyph independently and compare by age, including age zero."""
    cell = np.broadcast_to(np.arange(16), (896, 1, 16))
    hits = {}
    for t in SAVES:
        with np.load(folder/"forecasts"/f"{t}_Full.npz", allow_pickle=False) as f:
            predicted = decode(f["A_pixels"][:, None], cell)[0].reshape(7, 128, 16)
        counts = (predicted == truth).sum((1, 2))
        require(counts.tolist() == ages[str(t)], f"Inconsistent A ages at {folder.name} {t}")
        hits[t] = counts
    def avg(ticks):
        return (np.mean([hits[t] for t in ticks], axis=0)*100/2048).tolist()
    return dict(initial=avg([0]), after_A=avg([t-2000 for t in LATE]), after_Breakout=avg(LATE),
                before_A=avg([t+2000 for t in LATE]), final=avg([END]))


def exposure(folder):
    with np.load(folder/"clocks"/f"{END}.npz", allow_pickle=False) as f:
        counts = f["steps"]
    budget = K if folder.name == "Random" else WIDTH
    require(counts.dtype == np.int32 and counts.shape == (WIDTH,) and
            int(counts.sum()) == (END-31)*budget, "Incorrect exposure")
    with np.load(folder/"trace.npz", allow_pickle=False) as f:
        overlap = f["overlap"]
    return dict(writes=int(counts.sum()), unique=int(np.count_nonzero(counts)),
                minimum=int(counts.min()), maximum=int(counts.max()), mean=float(counts.mean()),
                consecutive_pct=100*float(overlap[1:].mean())/budget)


def run(out):
    probes = json.loads((out/"probes.json").read_text())
    ages = json.loads((out/"ages.json").read_text())
    truth = targets("right")[1]["correct"]
    for arm in ARMS:
        require(tuple(sorted(map(int, probes[arm]))) == SAVES and
                probes[arm]["0"] == probes["Random"]["0"], "Expected identical starting skill")
    trials = {a: traits(probes[a]) for a in ARMS}
    moves = {a: movement(out/a) for a in ARMS}
    result = dict(arms={}, rates=RATES, exposures={a: exposure(out/a) for a in ARMS},
                  outcomes=trials, comparison=compare(trials), movement=moves,
                  calibration=calibration(moves), probes=probes,
                  timing={a: timings(out/a, ages[a], truth) for a in ARMS})
    archive(out/"summary.json", result, False)
    print("Checked displacement, all timings and paired comparisons", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
