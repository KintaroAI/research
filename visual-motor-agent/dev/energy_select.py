"""Task 00217. Choose continuations from unassisted training assignments alone."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import learning_mask as M
import learning_mask_check as K


def runs(warm, start=None):
    return [f"{s}{rule}_s{seed}" for s, rules in (("Cold", M.ENERGY_RULES), ("Warm", warm))
            if start is None or start == s for rule in rules for seed in (1, 2)]


def minimum(report):
    return min(Fraction(r["n"]-r["a"] if i//2 != report["court_path"] else r["a"], r["n"])
               for i, r in enumerate(report["last_pure"]))


def measure(folder, start, seed):
    """Last 12k ticks only for ranking. All assignments, errors and states for identity."""
    end = M.CYCLES[start][-1]
    digest = sha256()
    with np.load(folder / "events.npz") as saved:
        starts = saved["starts"]
        choice = saved["choice"]
        error = saved["error"]
        np.testing.assert_array_equal(starts, M.schedule(seed, end))
        np.testing.assert_array_equal(choice[-12000:], error[-12000:].argmin(2))
        if saved["action"][-12000:].any():
            raise ValueError("Intervention after cutoff")
        for arr in (starts, choice, error):
            digest.update(arr.tobytes())
    boundaries = (folder / "boundaries.jsonl").read_text().splitlines()
    for line in boundaries:
        record = json.loads(line)
        del record["elapsed"]
        digest.update(json.dumps(record, sort_keys=True).encode())
    if json.loads(boundaries[-1])["step"] != end:
        raise ValueError("Missing final state")
    tail = starts[-12000:]
    report = K.decision(start, choice[-12000:], M.labels(seed, tail), tail % 2000 < 1969)
    return minimum(report), digest.hexdigest()


def rank(scores, signatures):
    """Use exact fractions even when the difference is one replay example."""
    order = sorted(scores, key=lambda r: (-min(scores[r]), -sum(scores[r]), r))
    distinct, duplicates = {}, {}
    for rule in order:
        key = tuple(signatures[rule])
        if key in distinct:
            duplicates[rule] = distinct[key]
        else:
            distinct[key] = rule
    return dict(warm=list(distinct.values())[:2], order=order, duplicates=duplicates,
                minima={k: list(map(float, v)) for k, v in scores.items()}, signatures=signatures)


def select(out):
    scores, signatures = {}, {}
    for rule in M.ENERGY_RULES:
        pair = [measure(out / f"Cold{rule}_s{seed}", "Cold", seed) for seed in (1, 2)]
        scores[rule], signatures[rule] = map(list, zip(*pair))
    return rank(scores, signatures)


def check(out, result):
    if result != select(out):
        raise ValueError("Selection could not be reproduced")
    events = json.loads((out / "events.json").read_text())["runs"]
    skills = json.loads((out / "skills.json").read_text())["skill"]
    if set(events) != set(runs(result["warm"])):
        raise ValueError("Missing audit")
    for name, passed in skills.items():
        spec = True
        for seed in (1, 2):
            run = f"{name}_s{seed}"
            start, _, _ = M.spec(run)
            raw = events[run]["raw"]
            score, _ = measure(out / run, start, seed)
            if minimum(raw) != score or raw["specialized"] != (score >= Fraction(95, 100)):
                raise ValueError("Specialization mismatch")
            spec &= raw["specialized"]
        print(name, f"specialization={spec} skill={passed} qualifies={spec and passed}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--list", choices=["all", "warm", "score"])
    mode.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = args.out / "selection.json"
    if args.list:
        warm = json.loads(path.read_text())["warm"]
        prefix = "score_" if args.list == "score" else ""
        print(" ".join(prefix + r for r in runs(warm, "Warm" if args.list == "warm" else None)))
    elif args.check:
        check(args.out, json.loads(path.read_text()))
    else:
        selected = select(args.out)
        path.write_text(json.dumps(selected, indent=2, allow_nan=False) + "\n")
        print("Advance", *selected["warm"])
