"""Task 00218. Recount Joint and Known from the 60k and long forecast archives on CPU."""
import argparse
from itertools import product
import json
from pathlib import Path

from auto_mask_recount import DOMAINS, SEEDS, by_key
from cadence_recount import EXAMS, KINDS, TICKS, require
import learning_mask_recount as L


STEPS = {"Long": (158000, 160000, 198000, 200000, 238000, 240000)}
RUNS = {f"Long{rule}_s{seed}": ("Long", rule, seed)
        for rule, seed in product(("C", "Known"), SEEDS)}


def decisions(report, rates):
    """Both worlds, both orders and both targets must meet the inclusive threshold."""
    rows = by_key(report["decisions"], "start", "seed", "last", "domain")
    expected = set(product(STEPS, SEEDS, DOMAINS, DOMAINS))
    require(rows.keys() == expected, "Missing or extra skill decisions")
    passed = True
    for key, row in rows.items():
        start, seed, last, d = key
        joint, known = (rates[start, rule, seed, last, d] for rule in ("C", "Known"))
        passed &= L.verify_skill(row, joint, known, {})
    require(report["skill"] is passed, "Wrong overall skill decision")
    return passed


def prefixes(report, archives, frames, masks):
    """Each 60k row must agree with both its original summary and its recorded detections."""
    require(report["prefix"].keys() == RUNS.keys(), "Wrong 60k runs")
    for run, (_, rule, seed) in RUNS.items():
        out, old = archives[rule]
        parent = f"Cold{rule}_s{seed}"
        saved = report["prefix"][run]
        require(saved.keys() == set(DOMAINS), (run, "60k worlds"))
        require(saved == old["scores"][parent]["60000"], (run, "60k summary changed"))
        _, data = L.checkpoint(out, frames, masks, parent, ("Cold", rule, seed), 60000)
        for d, records in data.items():
            L.verify_mean(saved[d], records, f"{parent} 60k {d}")


def recount(out, previous, joint, known, mixed):
    report = json.loads((out / "skills.json").read_text())
    archives = {r: (p, json.loads((p / "skills.json").read_text()))
                for r, p in (("C", joint), ("Known", known))}
    reference = archives["Known"][1]["previous"]
    require(report["ticks"] == list(TICKS), "Wrong forecast horizons")
    for rule, (_, original) in archives.items():
        require(original["ticks"] == list(TICKS) and original["previous"] == reference,
                (rule, "inconsistent forecast references"))
    frames, masks, _ = L.references(mixed, previous, reference)
    prefixes(report, archives, frames, masks)
    rates = L.scores(out, frames, masks, report, RUNS, steps=STEPS)
    passed = decisions(report, rates)
    block = len(EXAMS) * len(DOMAINS)
    print(f"Recounted {block*len(RUNS)*len(STEPS['Long'])} long forecasts, {block*len(RUNS)} at 60k, "
          f"{block*len(SEEDS)} vm-00199 references and {len(report['decisions'])} skill decisions.")
    for run in RUNS:
        for d in DOMAINS:
            kind = KINDS[d][0]
            a = report["prefix"][run][d][kind][1]
            b = report["scores"][run]["240000"][d][kind][1]
            print(f"{run} {kind} +16 at 60k {a:.4%}, at 240k {b:.4%}")
    print(f"Long skill={passed}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "previous", "joint", "known", "mixed"):
        p.add_argument("--" + arg, type=Path, required=True)
    recount(**vars(p.parse_args()))
