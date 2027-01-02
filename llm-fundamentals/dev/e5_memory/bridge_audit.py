"""F628 independent CPU recount of generated owners, visits and interventions.

Use F627's independent audit schedule and the saved unrestricted owner tokens.
No reader calls, production prompt builder, evaluator or scoring code.
"""
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np

from .read_audit import AXES, archive, requests


BASIC = {"Text", "Empty", "TextOpposite"}
EXTRA = {"Soft", "Opposite", "Reverse"}
CONTROLS = {"Empty", "Opposite", "Reverse"}
FIELDS = ("first", "emitted", "pred", "top")
PRIOR_ARMS = {"Text": "Text", "Empty": "Empty", "TextOpposite": "Text",
              "Soft": "Soft", "Opposite": "Soft", "Reverse": "Soft"}


def check(ok, where):
    if not ok:
        raise ValueError(f"F628 audit mismatch at {where}")


def verify_top(top, prediction, where):
    (winner, runner_up), (high, low) = top
    check(type(winner) is type(runner_up) is int and min(winner, runner_up) >= 0
          and winner != runner_up, (where, "token IDs"))
    check(math.isfinite(high) and math.isfinite(low) and high >= low and
          (prediction is None if high == low else isinstance(prediction, str)),
          (where, "scores or tie handling"))
    return winner


def verify_request(row, expected, where):
    coords, event, suffix, gold, addresses = expected
    check(all(type(row[k]) is int and row[k] == v for k, v in zip(AXES, coords)),
          (where, "coordinates"))
    check((row["event"], row["suffix"], row["gold"]) == (event, suffix, gold),
          (where, "event, question or answer"))
    check(row["address"].keys() == addresses.keys() and
          all(type(row["address"][k]) is type(v) and row["address"][k] == v
              for k, v in addresses.items()), (where, "archive pointers"))


def verify_rows(owners, rows, pilot, arms):
    panels, events = archive(pilot)
    check(len(rows) == 32*len(panels) == 4*len(owners), "row count")
    schedule = requests("owner", pilot, panels, events)
    for j, (owner, expected) in enumerate(zip(owners, schedule, strict=True)):
        verify_request(owner, expected, ("F627", j))
        for arm in ("Text", "Empty") if pilot else ("Text", "Empty", "Soft"):
            verify_top(owner["top"][arm], owner["pred"][arm], ("F627", j, arm))

    schedule = requests("city", pilot, panels, events)
    for i, (row, expected) in enumerate(zip(rows, schedule, strict=True)):
        verify_request(row, expected, ("F628", i))
        j = i//4
        check(row["person"] == owners[j]["gold"], (i, "original owner"))
        check(all(row[k].keys() == arms for k in FIELDS), (i, "arm coverage"))
        swapped = rows[i ^ 16]
        check(row["suffix"] == swapped["suffix"] and row["gold"] != swapped["gold"]
              and row["person"] != swapped["person"], (i, "actor swap"))
        # Only Reverse changes the source record. Opposite replaces just
        # the emitted owner token with the one from the other actor order.
        for arm in arms:
            origin = j ^ 4 if arm in {"TextOpposite", "Opposite", "Reverse"} else j
            source = PRIOR_ARMS[arm]
            prior = owners[origin]
            emitted = row["emitted"][arm]
            check(type(emitted) is int and emitted == prior["top"][source][0][0]
                  and row["first"][arm] == prior["pred"][source], (i, arm, "generated token"))
            verify_top(row["top"][arm], row["pred"][arm], (i, arm))
        if "Reverse" in arms:
            check(all(row[field]["Reverse"] == swapped[field]["Soft"] for field in FIELDS),
                  (i, "permutation of recalled context"))
    return panels


def recount(rows, arm):
    owner, raw, final = set(), set(), set()
    for i, row in enumerate(rows):
        if row["first"][arm] == row["person"]:
            owner.add(i)
        if row["pred"][arm] == row["gold"]:
            raw.add(i)
            if row["first"][arm] is not None:
                final.add(i)
    both = owner & final

    def complete(hits):
        return {i//32 for i in range(0, len(rows), 32) if hits.issuperset(range(i, i+32))}

    panels = complete(final)
    scores = dict(n=len(rows), owner=len(owner), raw=len(raw), final=len(final), both=len(both),
                  panels=len(panels), both_panels=len(complete(both)),
                  reversal_pairs=sum((i ^ 16) in final for i in final)//2,
                  first_ties=sum(r["first"][arm] is None for r in rows),
                  final_ties=sum(r["pred"][arm] is None for r in rows))
    for key in AXES[1:]:
        scores[key] = [sum(rows[i][key] == value for i in final) for value in (0, 1)]
    return scores, panels


def qualify(scores, n):
    text, empty = scores["Text"], scores["Empty"]
    return dict(overall=100*text["final"] >= 85*n,
                role=100*min(text["role"]) >= 75*(n//2),
                verb=100*min(text["verb"]) >= 75*(n//2),
                panels=text["panels"]*4 >= n//32,
                reversal=100*text["reversal_pairs"] >= 70*(n//2),
                empty=2*empty["final"] <= n and empty["panels"] == 0,
                opposite=4*(text["final"]-scores["TextOpposite"]["final"]) >= n)


def intervals(panels, solved, pairs):
    """Resample first-seen unordered pairs, keeping all their panels together."""
    groups = list(dict.fromkeys(panels))
    check(len(groups) == 24, "test name pairs")
    members = np.array([[pair == key for pair in panels] for key in groups], dtype=np.int64)
    draws = np.random.default_rng(628).integers(len(groups), size=(20000, len(groups)))
    denominator = members.sum(axis=1)[draws].sum(axis=1)
    result = {}
    soft = solved["Soft"]
    check(pairs.keys() == CONTROLS | {"Text"}, "comparators")
    for arm, paired in pairs.items():
        other = solved[arm]
        counts = dict(gained=len(soft-other), lost=len(other-soft), retained=len(soft & other))
        check(all(type(paired[k]) is int and paired[k] == v for k, v in counts.items()),
              (arm, "complete panel changes"))
        delta = np.array([int(i in soft)-int(i in other) for i in range(len(panels))])
        numerator = (members @ delta)[draws].sum(axis=1)
        ci = np.percentile(100*numerator/denominator, [2.5, 97.5])
        saved = paired["ci95_pp"]
        check(len(saved) == 2 and np.allclose(ci, saved, atol=1e-9, rtol=0),
              (arm, "cluster interval", ci, saved))
        result[arm] = dict(**counts, ci95_pp=ci.tolist())
    return result


def audit(owners, section, pilot):
    rows = section["rows"]
    arms = BASIC if "Soft" not in section["scores"] else BASIC | EXTRA
    check(section["scores"].keys() == arms, "scored arms")
    panels = verify_rows(owners, rows, pilot, arms)
    scores, solved = {}, {}
    for arm in sorted(arms):
        scores[arm], solved[arm] = recount(rows, arm)
        saved = section["scores"][arm]
        for k in ("owner", "final", "both", "panels", "both_panels", "raw"):
            check(type(saved[k]) is int and saved[k] == scores[arm][k], (arm, k))
        for k in saved.keys() & scores[arm].keys():
            check(saved[k] == scores[arm][k], (arm, k))
    gates = qualify(scores, len(rows))
    qualified = all(gates.values())
    if "gates" in section:
        expected = dict(accuracy=gates["overall"], groups=gates["role"] and gates["verb"],
                        panels=gates["panels"], swaps=gates["reversal"],
                        empty=gates["empty"], exchange=gates["opposite"])
        check(section["gates"] == expected, "reader gate details")
    check(section["qualified"] is qualified, ("qualification", gates))
    check(("Soft" in arms) == (not pilot and qualified), "recall admission")
    result = dict(rows=len(rows), panels=len(panels), clusters=len(set(panels)), scores=scores,
                  gates=gates, qualified=qualified, passed=None, pairs={})
    if pilot or not qualified:
        check(section["passed"] is None and section["pairs"] == {}, "premature comparison")
        return result
    pairs = intervals(panels, solved, section["pairs"])
    criteria = dict(both=10*scores["Soft"]["both"] >= 7*len(rows),
                    retained=2*pairs["Text"]["retained"] >= scores["Text"]["panels"],
                    bounds=all(pairs[a]["ci95_pp"][0] > 0 for a in CONTROLS))
    passed = all(criteria.values())
    check(section["passed"] is passed, ("main decision", criteria))
    result.update(criteria=criteria, pairs=pairs, passed=passed)
    return result


def run(prior, out, spec):
    hashes = {}

    def read(path, key):
        raw = path.read_bytes()
        hashes[key] = sha256(raw).hexdigest()
        return json.loads(raw)

    contract = read(spec, "spec")
    hashes["plan"] = sha256(spec.with_suffix(".md").read_bytes()).hexdigest()
    check(contract["id"] == "memory-reader" and contract["plan_sha256"] == hashes["plan"],
          "frozen plan")
    report = dict(sha256=hashes)
    for split in ("pilot", "test"):
        path = out/(split+".json")
        if split == "test":
            if not path.exists():
                break
            check(report["pilot"]["qualified"], "main despite failed pilot")
        owners = read(prior/path.name, "prior_"+split)["owner"]["rows"]
        report[split] = audit(owners, read(path, split), split == "pilot")
    report["pilot_only"] = "test" not in report
    (out/"audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for stage in ("pilot", "test"):
        if stage in report:
            r = report[stage]
            print("F628 verified", stage, r["rows"], "rows, qualified", r["qualified"],
                  "pass", r["passed"])


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: python -B -m e5_memory.bridge_audit PRIOR OUT SPEC")
    run(*map(Path, sys.argv[1:]))
