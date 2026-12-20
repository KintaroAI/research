"""Task 00218. Compare Joint and Known through 240k, including each frozen path."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

import joint_long as J
import learning_mask as M
import learning_mask_eval as L


STEPS = M.checkpoints("Long")
ENDS = M.cycles("Long")
DOMAINS = M.A.ROUTES


def checkpoint(out, run, step, marks, visible):
    """Keep detections paired across both paths and selected forecasts on each recording."""
    weights = L.digests(out, run, step)
    scores, paths, rows = {}, {}, {}
    for d in DOMAINS:
        rows[d] = []
        records = {r: [] for r in DOMAINS}
        selected_a = raw_a = ties = n = 0
        for name in L.E.EXAMS:
            raw, choice, error = L.load(out, run, step, d, name, marks, weights)
            np.testing.assert_array_equal(np.isfinite(raw["selected"]["dist"]), visible[d, name])
            row = L.C.measure(raw["selected"], d)
            tie = error[:, 0] == error[:, 1]
            selected_a += int((choice == 0).sum())
            raw_a += int((error[:, 0] <= error[:, 1]).sum())
            ties += int(tie.sum())
            n += len(choice)
            row["a"] = [(choice == 0).mean()] * len(L.C.TICKS)
            row["ties"] = [tie.mean()] * len(L.C.TICKS)
            rows[d].append(row)
            for route in DOMAINS:
                records[route].append(L.C.measure(raw[route], d))
        scores[d] = L.means(rows[d])
        paths[d] = dict(n=n, selected_a=selected_a, raw_a=raw_a, ties=ties,
                        hits={r: float(L.accuracy(records[r], d)) for r in DOMAINS})
    return scores, paths, rows


def comparisons(rates, omit=None):
    """Apply both absolute and relative checks using exact per-recording fractions."""
    tests = []
    cycles = [end for end in ENDS if end != omit]
    for seed, last, d in product((1, 2), DOMAINS, DOMAINS):
        def average(rule):
            return sum(rates[seed, rule, last, d, end] for end in cycles) / len(cycles)
        tests.append(L.decision("Long", seed, last, d, average("C"), average("Known"), None))
    return tests


def collect(out, previous, joint, known, mixed):
    marks = L.F.marks(mixed)
    visible = {}
    L.baseline(previous, marks, visible)
    prefixes, scores, paths, phases, rates = {}, {}, {}, {}, {}
    common = {}
    for run, (_, rule, seed) in M.LONG_SPECS.items():
        folder = J.source(run, joint, known)
        info = json.loads((out / run / "info.json").read_text())
        settings = [info[k] for k in ("stream_sha256", "draws_sha256", "mask_sha256", "config", "seed", "first")]
        if settings != common.setdefault(seed, settings):
            raise ValueError("Unmatched training conditions")
        old = json.loads((folder.parent / "skills.json").read_text())
        prefixes[run] = old["scores"][folder.name][str(J.RESUME)]
        if info["prefix"] != folder.name or info["resume_tick"] != J.RESUME:
            raise ValueError("Incorrect starting checkpoint")
        scores[run], paths[run], phases[run] = {}, {}, {}
        groups = {(last, d): [] for last, d in product(DOMAINS, repeat=2)}
        for step in STEPS:
            end, last = L.phase(run, step)
            s, diag, rows = checkpoint(out, run, step, marks, visible)
            scores[run][str(step)] = s
            paths[run][str(step)] = diag
            for d in DOMAINS:
                rates[seed, rule, last, d, end] = L.accuracy(rows[d], d)
                groups[last, d].extend(rows[d])
        for (last, d), rows in groups.items():
            phases[run].setdefault(last, {})[d] = L.means(rows)
    decisions = comparisons(rates)
    skill = all(v["passed"] for v in decisions)
    omission = {str(end): comparisons(rates, end) for end in ENDS}
    return dict(ticks=list(L.C.TICKS), prefix=prefixes, scores=scores, paths=paths,
                phases=phases, decisions=decisions, skill=skill, omit=omission)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "mixed", "previous", "joint", "known"):
        p.add_argument("--" + arg, type=Path, required=True)
    args = p.parse_args()
    result = collect(**vars(args))
    (args.out / "skills.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for row in result["decisions"]:
        print(row["seed"], "after", row["last"], row["domain"], "Joint", f"{row['auto']:.5%}",
              "Known", f"{row['known']:.5%}", "pass", row["passed"])
    for end, rows in result["omit"].items():
        print("Omitting", end, "passes", sum(row["passed"] for row in rows), "of", len(rows))
    persistence = json.loads((args.out / "events.json").read_text())["persistence"]
    print("Persistence", persistence, "skill", result["skill"], "full pass", persistence and result["skill"])
