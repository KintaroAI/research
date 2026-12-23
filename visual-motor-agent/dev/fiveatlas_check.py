"""Task 00402. Check the comparison against individual test records and assignments."""
import argparse
from itertools import permutations
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from fiveatlas import Source, require


def check_visits(source, record):
    """Walk intervals and align their boundaries to the forecast clock."""
    paths = {321:(306,"stream.npz"), 324:(309,"stream.npz"), 395:(380,"stream/stream.npz")}
    with np.load(BytesIO(source.read(*paths[record["seed"]]))) as z:
        labels = z["labels"]
    step = record["stride"]
    result = {k:dict(total=0, eligible=0, single=[0]*5, mixed=0, pairs=0, switches=0)
              for k in ("A","D","Discs")}
    start = 0
    while start < len(labels):
        stop = start+1
        while stop < len(labels) and labels[stop] == labels[start]:
            stop += 1
        value = result[("D","Discs","A")[labels[start]]]
        value["total"] += 1
        # Clip i has zero-based span [i*step, i*step + 32).
        first, after = (start+step-1)//step, (stop-32)//step+1
        if first < after:
            actual = set(record["clips"][first:after])
            value["eligible"] += 1
            if len(actual) == 1:
                value["single"][int(actual.pop())-1] += 1
            else:
                value["mixed"] += 1
            value["pairs"] += after-first-1
            choices = record["writers"][first:after]
            value["switches"] += sum(a != b for a,b in zip(choices, choices[1:]))
        start = stop
    require(result == record["visits"], "Wrong whole-visit assignment")


def check_record(source, summary, record):
    n, arm = record["n"], record["arm"]
    samples = record["scores"]
    original = summary["arms"][arm]
    require([p["t"] for p in samples] == summary["saves"], "Changed measurements")
    fields = ("A","D","joint","Discs","poison")
    forced = ("First","Second","Third","Fourth","Fifth")
    initial = set(range(1,6))
    trios = set(permutations(range(5),3))
    first = None
    passed = True
    for p in samples:
        t = p["t"]
        row = json.loads(source.read(n, f"{arm}/test_{t}.json"))
        require(row == original["rows"][str(t)], "Test file differs from summary")
        auto = row["Auto"]
        require(p["auto"] == [auto["pct"][k] for k in fields], "Wrong open result")
        for j, model in enumerate(forced):
            require(p["models"][j] == [row[model]["pct"][k] for k in fields], "Wrong forced result")
            require(p["selections"][j] == [auto["choice"][w][j] for w in ("A","D","Discs")],
                    "Wrong read counts")
            if row[model]["pct"]["A"] < 80:
                initial.discard(j+1)
        d = original["distinct"][str(t)]
        usable = {z for z in permutations(range(5),3) if list(z[:2]) in d["pairs"] and z[2] in d["food"]}
        require(len(usable) == p["distinct"], "Wrong number of trios")
        if t >= record["late"]:
            trios &= usable
        a, b, j, food, _ = p["auto"]
        gate = a >= 80 and food >= 45
        full = gate and b >= 80 and j >= 60
        if first is None and full:
            first = t
        ok = (full and bool(usable)) if t >= record["late"] else gate
        require(ok == p["ok"], "Misclassified reading")
        passed &= ok
    require((passed, first, sorted(initial), len(trios)) ==
            (record["pass"],record["first"],record["persistent"],record["trios"]),
            "Incorrect history")
    with np.load(BytesIO(source.read(n, f"{arm}/training.npz"))) as logs:
        require([int(x)-1 for x in record["writers"]] == logs["chosen"].tolist(), "Mislabelled writer")
        if record["live"]:
            check_visits(source, record)
            require([int(x)-1 for x in record["clips"]] == logs["active"].tolist(),
                    "Mislabelled incumbent")
            require(record["updates"] == len(logs["writes"])-int((logs["writes"] == 5).sum()),
                    "Wrong gradient budget")
        else:
            require(record["updates"] == len(logs["chosen"])*469, "Wrong episode budget")


def verify(base, out):
    source = Source(base)
    report = json.loads((out/"summary.json").read_text())
    records = report["records"]
    count = 0
    for n in range(367,387):
        original = json.loads(source.read(n, "summary.json"))
        selected = [r for r in records if r["n"] == n]
        require([r["arm"] for r in selected] == list(original["arms"]), "Policy list changed")
        for r in selected:
            check_record(source, original, r)
            count += len(r["scores"])
    require(len(records) == 40, "Expected 40 policy runs")
    for key, digest in report["inputs"].items():
        directory, path = key.split("/",1)
        source.read(int(directory.split("_")[1]), path)
        require(source.inputs[key] == digest, "Wrong input checksum")
    print(f"Compared {len(records)} policies and {count} readings against the individual files.")
    (out/"verification.json").write_text(json.dumps(dict(policies=len(records), readings=count,
         hashes=len(source.inputs)), indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    verify(args.base, args.out)
