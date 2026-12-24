"""Task 00420. One changed write budget, three matched open evaluation series."""
import argparse
import json
from pathlib import Path

import numpy as np

from folio_eval import archive
from priming_audit import require
import ratecontrol as base
import ratecontrol_scores as reference
from shift_scores import targets
from tencontest_eval import TOTALS
from writebudget import ARM, ARMS, CONTROL, K, verified

EXITS = tuple(t for t in base.SAVES if t > 0 and t % 6000 == 0)
LATE = reference.LATE


def acquisition(rows):
    """First saved crossing and first consecutive pair, even across irregular save gaps."""
    baseline = max(rows["4000"][m]["counts"]["ball"]["hits"] for m in ("Copy", "Full"))
    minimum = baseline + (TOTALS["ball"]+9)//10
    passed = [t for t in EXITS if rows[str(t)]["Full"]["counts"]["ball"]["hits"] >= minimum]
    pair = next(([a, b] for a, b in zip(EXITS, EXITS[1:]) if a in passed and b in passed), None)
    return dict(minimum_hits=minimum, first=next(iter(passed), None), first_pair=pair, passed=passed)


def between_visits(rows):
    """Average each score over the same three visits at all three elapsed times."""
    result = {}
    for world, offset, metrics in (("Discs", -4000, ("food", "poison")),
                                   ("A", -2000, ("A",)), ("Breakout", 0, ("ball", "paddle"))):
        exits = [t+offset for t in LATE]
        for k in metrics:
            def mean(delay):
                hits = sum(rows[str(t+delay)]["Full"]["counts"][k]["hits"] for t in exits)
                return 100*hits/(len(exits)*TOTALS[k])
            practiced, middle, before = (mean(delay) for delay in (0, 2000, 4000))
            result[k] = dict(world=world, exits=exits, practiced=practiced, middle=middle,
                             before=before, drop=practiced-before)
    return result


def compare(outcomes, gaps):
    old, new = gaps["Random"], gaps[ARM]
    discs = {}
    for k in ("food", "poison"):
        change = new[k]["before"]-old[k]["before"]
        extra_drop = new[k]["drop"]-old[k]["drop"]
        discs[k] = dict(change=change, extra_drop=extra_drop, kept=change >= -3 and extra_drop <= 3)
    gain = new["ball"]["practiced"]-old["ball"]["practiced"]
    kept = all(d["kept"] for d in discs.values())
    return dict(ball_gain=gain, improved=gain >= 5, discs=discs, kept_discs=kept,
                useful=outcomes[ARM]["joint"] and gain >= 5 and kept)


def exposure(folder):
    """Count actual Adam writes with the 30% budget, including the first unpaired mask."""
    with np.load(folder/"clocks"/f"{base.END}.npz", allow_pickle=False) as data:
        c = data["steps"]
    require(c.shape == (base.WIDTH,) and c.dtype == np.int32 and c.min() >= 0
            and c.max() <= base.END-31 and c.sum(dtype=np.int64) == (base.END-31)*K,
            "Wrong write counts")
    with np.load(folder/"trace.npz", allow_pickle=False) as data:
        overlap = data["overlap"]
    require(overlap.shape == (base.END-31,) and overlap[0] == 0
            and 0 <= overlap.min() <= overlap.max() <= K, "Bad adjacent overlap")
    return dict(writes=int(c.sum()), unique=int(np.count_nonzero(c)), mean=float(c.mean()),
                minimum=int(c.min()), maximum=int(c.max()),
                consecutive_pct=100*float(overlap[1:].mean())/K)


def run(out, control):
    files = base.manifest(control, CONTROL)
    old = json.loads(verified(control, files, "summary.json").read_text())
    probes = json.loads((out/"probes.json").read_text())
    ages = json.loads((out/"ages.json").read_text())
    outcomes, gaps, speed = {}, {}, {}
    for arm in ARMS:
        rows = probes[arm]
        require(tuple(sorted(map(int, rows))) == base.SAVES and rows["0"] == probes["Random"]["0"],
                "Unpaired evaluations")
        outcomes[arm] = reference.traits(rows)
        gaps[arm] = between_visits(rows)
        speed[arm] = acquisition(rows)
        require(outcomes[arm]["ball_pass"] == [t in speed[arm]["passed"] for t in LATE[1:]],
                "Inconsistent acquisition criteria")
        for k, values in gaps[arm].items():
            w = values["world"]
            late = outcomes[arm]["late"]
            require(values["practiced"] == late["after"][w][k] and
                    values["before"] == late["before"][w][k], "Inconsistent late comparisons")
        if arm != ARM:
            require(old["probes"][arm] == rows and old["outcomes"][arm] == outcomes[arm],
                    "Archived control changed")
    truth = targets("right")[1]["correct"]
    movement = {**old["movement"], ARM: reference.movement(out/ARM)}
    exposures = {**old["exposures"], ARM: exposure(out/ARM)}
    timing = {**old["timing"], ARM: reference.timings(out/ARM, ages[ARM], truth)}
    result = dict(arms=[ARM], controls=list(base.ARMS), control_manifest=CONTROL,
                  rates={**base.RATES, ARM: base.RATES["Random"]}, probes=probes, timing=timing,
                  movement=movement, exposures=exposures, gaps=gaps, outcomes=outcomes, speed=speed,
                  comparison=compare(outcomes, gaps))
    archive(out/"summary.json", result, False)
    print("Checked three methods, paired visits, timings, crossings and write counts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    run(**vars(parser.parse_args()))
