"""Task 00217. Verify raw forecast choices, frozen scores and skill decisions on CPU.

Read detector records for the six rules, their continuations and both vm-00201
controls. Use vm-00170 eligibility and vm-00199 hits for the starting reference.
No model or training policy is run here.
"""
import argparse
from itertools import product
import json
from pathlib import Path

from auto_mask_recount import DOMAINS, SEEDS, by_key
from cadence_recount import EXAMS, TICKS, require
import learning_mask_recount as L


def runs(warm):
    rules = tuple("ABCDEF")
    require(isinstance(warm, list) and 1 <= len(warm) <= 2 and len(set(warm)) == len(warm)
            and set(warm) <= set(rules), "Expected one or two distinct continuation rules")
    return {f"{start}{rule}_s{seed}": (start, rule, seed)
            for start, letters in (("Cold", rules), ("Warm", warm))
            for rule, seed in product(letters, SEEDS)}


def decisions(report, rates, controls, old):
    """Recompute each rule's decision across both seeds, both visit orders and both targets."""
    rows = by_key(report["decisions"], "start", "rule", "seed", "last", "domain")
    require(rows.keys() == rates.keys(), "Missing or extra skill decisions")
    skill = {}
    for key, auto in rates.items():
        start, rule, seed, last, domain = key
        known = controls[start, "Known", seed, last, domain]
        passed = L.verify_skill(rows[key], auto, known, old)
        name = start + rule
        skill[name] = skill.get(name, True) and passed
    require(report["skill"] == skill, "Wrong overall skill decision")
    return skill


def recount(out, mixed, previous, control):
    current = runs(json.loads((out / "selection.json").read_text())["warm"])
    report = json.loads((out / "skills.json").read_text())
    baseline = json.loads((control / "skills.json").read_text())
    require(report["ticks"] == baseline["ticks"] == list(TICKS), "Wrong forecast horizons")
    frames, masks, old = L.references(mixed, previous, report["previous"])
    require(baseline["previous"] == report["previous"], "Mismatched vm-00199 references")
    controls = L.scores(control, frames, masks, baseline)
    L.decisions(baseline, controls, old)
    rates = L.scores(out, frames, masks, report, current)
    skill = decisions(report, rates, controls, old)
    records = len(EXAMS) * len(DOMAINS)

    def count(specs):
        return records * sum(len(L.STEPS[start]) for start, _, _ in specs.values())

    print(f"Recounted {count(current)} forecasts, {count(L.RUNS)} vm-00201 controls and "
          f"{records * len(SEEDS)} vm-00199 references. Verified {len(rates)} skill decisions.")
    for name, passed in skill.items():
        print(f"{name} skill={passed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "mixed", "previous", "control"):
        parser.add_argument("--" + arg, type=Path, required=True)
    recount(**vars(parser.parse_args()))
