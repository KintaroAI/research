"""Task 00421. Measure held-out performance before relearning and during the return."""
import argparse
import json
from pathlib import Path

import numpy as np

from folio_eval import archive, decode
from longabsence import ARMS, BUDGETS, END, RATES, SAVES
from priming_audit import require
from ratecontrol import WIDTH
from salience_displacement import displacement
from shift_scores import targets
from tencontest_eval import TOTALS

BOUNDARIES = (0, 100000, 200000, 300000, END)
AWAY = tuple(t for t in SAVES if 100000 < t <= 300000)
RETURN = tuple(t for t in SAVES if t > 300000)


def letters(rows):
    """The 300k evaluation precedes the very first frame of the new A block."""
    def value(t):
        return rows[str(t)]["Full"]["pct"]["A"]

    practiced, before = value(100000), value(300000)
    worst = min(AWAY, key=value)

    def first_drop(points):
        return next((t for t in AWAY if practiced-value(t) >= points), None)

    def close(t):
        return practiced-value(t) <= 5

    lost = next((t for t in AWAY if not close(t)), None)
    recovered = None if lost is None else next((t for t in SAVES if t > lost and close(t)), None)
    delay = 0 if close(300000) else next((t-300000 for t in RETURN if close(t)), None)
    return dict(practiced=practiced, after_discs=value(200000), before=before, final=value(END),
                drop=practiced-before, worst=value(worst), worst_tick=worst,
                first10=first_drop(10), first30=first_drop(30), lost=lost, recovered=recovered,
                return_delay=delay, retained=min(practiced, before) >= 80 and practiced-before <= 10)


def objects(rows):
    """Measure retention separately from the ability to acquire the ball."""
    def series(k, start):
        x = [rows[str(t)]["Full"]["pct"][k] for t in BOUNDARIES if t >= start]
        result = dict(practiced=x[0], final=x[-1], drop=x[0]-x[-1])
        if k in ("food", "poison"):
            result.update(after_breakout=x[1], within_five=result["drop"] <= 5)
        return result

    scores = {k: series(k, 200000 if k in ("food", "poison") else 300000)
              for k in ("food", "poison", "ball", "paddle")}
    source = max(rows["200000"][mode]["counts"]["ball"]["hits"] for mode in ("Copy", "Full"))
    hits = rows["300000"]["Full"]["counts"]["ball"]["hits"]
    scores["ball"].update(threshold=100*source/TOTALS["ball"]+10,
                          acquired=100*(hits-source) >= 10*TOTALS["ball"])
    return scores


def timings(folder, ages, truth):
    """Check the independent age counts against the original glyph reader."""
    cells = np.broadcast_to(np.arange(16), (896, 1, 16))
    result = {}
    for t in SAVES:
        with np.load(folder/"forecasts"/f"{t}_Full.npz", allow_pickle=False) as archive_data:
            labels = decode(archive_data["A_pixels"][:, None], cells)[0].reshape(7, 128, 16)
        hits = (labels == truth).sum((1, 2))
        require(hits.tolist() == ages[str(t)], f"Letter timing mismatch at {folder.name} {t}")
        result[str(t)] = (100*hits/2048).tolist()
    return result


def usage(folder):
    k = BUDGETS[folder.name]
    with np.load(folder/"clocks"/f"{END}.npz", allow_pickle=False) as data:
        steps = data["steps"]
    require(steps.shape == (WIDTH,) and steps.dtype == np.int32 and steps.min() >= 0
            and steps.max() <= END-31 and steps.sum(dtype=np.int64) == (END-31)*k,
            "Bad final write budget")
    with np.load(folder/"trace.npz", allow_pickle=False) as data:
        overlap = data["overlap"]
    require(overlap.shape == (END-31,) and overlap[0] == 0
            and 0 <= overlap.min() <= overlap.max() <= k, "Bad adjacent overlap")
    return dict(writes=int(steps.sum()), unique=int(np.count_nonzero(steps)), mean=float(steps.mean()),
                minimum=int(steps.min()), maximum=int(steps.max()),
                consecutive_pct=100*float(overlap[1:].mean())/k)


def movement(folder):
    return dict(blocks=[displacement(folder, t-100000, t) for t in BOUNDARIES[1:]],
                absence=displacement(folder, 100000, 300000), total=displacement(folder, 0, END))


def run(out):
    probes = json.loads((out/"probes.json").read_text())
    ages = json.loads((out/"ages.json").read_text())
    truth = targets("right")[1]["correct"]
    results = dict(arms=list(ARMS), rates=RATES, budgets=BUDGETS, probes=probes,
                   outcomes={}, movement={}, timing={}, exposures={})
    for arm in ARMS:
        p = probes[arm]
        require(tuple(sorted(map(int, p))) == SAVES and p["0"] == probes[ARMS[0]]["0"],
                "Unpaired open questions")
        results["outcomes"][arm] = dict(A=letters(p), **objects(p))
        results["timing"][arm] = timings(out/arm, ages[arm], truth)
        results["movement"][arm] = movement(out/arm)
        results["exposures"][arm] = usage(out/arm)
        print("Checked", arm, "switches, recovery, letter timings, movement and writes", flush=True)
    archive(out/"summary.json", results, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
