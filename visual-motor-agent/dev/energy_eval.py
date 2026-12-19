"""Task 00217. Score raw error choices against matched vm-00201 controls."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

import energy_select as S
import learning_mask as M
import learning_mask_eval as L


def read_run(out, run, marks, visible):
    """Keep hit counts until after threshold comparisons, including for Known."""
    start, rule, seed = M.spec(run)
    groups = {(last, d): [] for last, d in product(M.A.ROUTES, repeat=2)}
    scores, phases, rates = {}, {}, {}
    for step in M.checkpoints(start):
        _, last = L.phase(run, step)
        weights = L.digests(out, run, step)
        scores[str(step)] = {}
        for d in M.A.ROUTES:
            rows = []
            for name in L.E.EXAMS:
                raw, choice, error = L.load(out, run, step, d, name, marks, weights)
                selected = raw["selected"]
                np.testing.assert_array_equal(np.isfinite(selected["dist"]), visible[d, name])
                row = L.C.measure(selected, d)
                row["a"] = [(choice == 0).mean()] * len(L.C.TICKS)
                row["ties"] = [(error[:, 0] == error[:, 1]).mean()] * len(L.C.TICKS)
                rows.append(row)
            scores[str(step)][d] = L.means(rows)
            groups[last, d].extend(rows)
    for (last, d), rows in groups.items():
        phases.setdefault(last, {})[d] = L.means(rows)
        rates[start, rule, seed, last, d] = L.accuracy(rows, d)
    return scores, phases, rates


def match(out, control, run):
    start, _, seed = M.spec(run)
    info = json.loads((out / run / "info.json").read_text())
    for rule in ("Auto", "Known"):
        path = control / f"{start}{rule}_s{seed}" / "info.json"
        reference = json.loads(path.read_text())
        for key in ("stream_sha256", "draws_sha256", "mask_sha256", "config", "seed", "first", "block", "start"):
            if info[key] != reference[key]:
                raise ValueError(f"{run} differs from {path} in {key}")


def collect(out, previous, mixed, control):
    marks = L.F.marks(mixed)
    warm = json.loads((out / "selection.json").read_text())["warm"]
    visible = {}
    old, reference = L.baseline(previous, marks, visible)
    scores, phases, rates = {}, {}, {}
    for start, seed in product(M.CYCLES, (1, 2)):
        _, _, known = read_run(control, f"{start}Known_s{seed}", marks, visible)
        rates.update(known)
    decisions, skill = [], {}
    for run in S.runs(warm):
        match(out, control, run)
        scores[run], phases[run], exact = read_run(out, run, marks, visible)
        start, rule, seed = M.spec(run)
        key = start + rule
        for last, d in product(M.A.ROUTES, repeat=2):
            auto = exact[start, rule, seed, last, d]
            known = rates[start, "Known", seed, last, d]
            original = reference[seed, d] if start == "Warm" else None
            row = L.decision(start, seed, last, d, auto, known, original)
            decisions.append(dict(rule=rule, **row))
            skill[key] = skill.get(key, True) and row["passed"]
    return dict(ticks=list(L.C.TICKS), scores=scores, phases=phases, previous=old, decisions=decisions, skill=skill)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "mixed", "previous", "control"):
        p.add_argument("--" + arg, type=Path, required=True)
    args = p.parse_args()
    result = collect(**vars(args))
    (args.out / "skills.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for row in result["decisions"]:
        print(row["start"] + row["rule"], row["seed"], "last", row["last"], row["domain"],
              f"{row['auto']:.4%}", "Known", f"{row['known']:.4%}", row["passed"])
