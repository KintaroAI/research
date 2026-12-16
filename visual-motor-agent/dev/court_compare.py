"""Compare matched forecast interventions on discs and a scripted court.

Example: ./venv/bin/python court_compare.py --court ~/data/research/visual-motor-agent/exp_00171 --discs ~/data/research/visual-motor-agent/exp_00161
The decision records retain the four paired exams and each omission. Printed
changes are percentage points, averaged over training seeds within each world.
"""
import argparse
import json
from pathlib import Path
from statistics import mean


def read(record, kind):
    rows = {}
    for key, value in record.items():
        if f" {kind} " not in key:
            continue
        pair, tick = key.rsplit(f" {kind} ", 1)
        label = (pair, tick)
        if label in rows:
            raise ValueError("Duplicate comparison")
        changes = value["mean"]
        if len(changes) != 2 or len(value["delta"]) != 4 or len(value["omissions"]) != 6:
            raise ValueError(f"Expected paired results on four exams with two seeds and six omissions for {key}")
        for j in range(2):
            if abs(mean(delta[j] for delta in value["delta"]) - changes[j]) > 1.e-10:
                raise ValueError(f"Per-seed and per-exam changes disagree for {key}")
        verdict = value["verdict"]
        if verdict not in ("ahead", "behind", "unresolved"):
            raise ValueError(f"Unexpected decision for {key}")
        rows[label] = (100*mean(changes), verdict, value["omissions"].count(verdict))
    return rows


def compare(court, discs):
    ball = read(court, "ball")
    food = read(discs, "food")
    if not ball or ball.keys() != food.keys():
        raise ValueError("Both worlds must have the same intervention and reference at every offset")
    rows = ["| Comparison | Offset | Food (pp) | Decision | Ball (pp) | Decision |",
            "|---|---:|---:|---|---:|---|"]
    for pair, tick in ball:
        cells = [pair, tick]
        for records in (food, ball):
            change, verdict, same = records[pair, tick]
            cells.extend([f"{change:+.2f}", f"{verdict} ({same}/6)"])
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def report(court, discs):
    def load(name):
        return compare(*(json.loads((d/name).read_text()) for d in (court, discs)))
    out = load("decisions.json")
    if (court/"probe_decisions.json").exists() or (discs/"probe_decisions.json").exists():
        out += "\n\n### Eight frames after a gap\n\n" + load("probe_decisions.json")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--court", required=True, type=Path)
    p.add_argument("--discs", required=True, type=Path)
    args = p.parse_args()
    print(report(args.court, args.discs))
