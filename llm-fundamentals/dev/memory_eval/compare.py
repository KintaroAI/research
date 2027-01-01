"""Match eligible questions before counting wins. Read saved runs, no model calls."""
from collections import Counter
import json


METRICS = ("all", "any", "first", "em", "em_all", "abstained", "empty")


def read(folder, system):
    report = json.loads((folder / "report.json").read_text())
    expected = { (r["dataset"], r["scale"]): r["queries"]
                 for r in report["results"] if r["system"] == system }
    if not expected:
        raise ValueError(f"no system {system} in {folder}")
    rows = {}
    with (folder / "queries.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["system"] != system:
                continue
            key = (row["dataset"], row["scale"], row["case"], row["index"])
            if key in rows:
                raise ValueError(f"duplicate query {key}")
            rows[key] = row
    if Counter(key[:2] for key in rows) != expected:
        raise ValueError("incomplete query log")
    return report, rows


def paired(folder, baseline, candidate, other=None, metric="all"):
    old, a = read(folder, baseline)
    new, b = read(other or folder, candidate)
    for field in ("version", "digest", "k", "reader", "model_revision"):
        if old.get(field) != new.get(field):
            raise ValueError(f"unmatched {field}")
    reader = old["reader"]
    if old["plugins"].get(reader) != new["plugins"].get(reader):
        raise ValueError("reader plugin changed")
    if a.keys() != b.keys():
        raise ValueError("unmatched query log")
    results = {}
    for key, before in a.items():
        after = b[key]
        if any(before[x] != after[x] for x in ("at", "support", "group")):
            raise ValueError(f"unmatched query {key}")
        left, right = [r["scores"].get(metric) for r in (before, after)]
        if left is right is None:
            continue
        if left not in (0, 1) or right not in (0, 1):
            raise ValueError(f"unmatched eligibility for {metric}")
        dataset, scale, case, index = key
        result = results.setdefault(key[:2], dict(dataset=dataset, scale=scale, n=0,
                                                  baseline=0, candidate=0, gained=[], lost=[]))
        result["n"] += 1
        result["baseline"] += left
        result["candidate"] += right
        if left != right:
            result["gained" if right else "lost"].append(dict(case=case, index=index, group=before["group"]))
    if not results:
        raise ValueError(f"no eligible questions for {metric}")
    return dict(metric=metric, digest=old["digest"], k=old["k"], baseline=baseline,
                candidate=candidate, results=list(results.values()))


def show(data):
    print(f"{data['metric']} at k={data['k']} · {data['baseline']} → {data['candidate']}")
    for row in data["results"]:
        print(f"{row['dataset']} {row['scale']} · {row['baseline']} → {row['candidate']} "
              f"of {row['n']} · gained {len(row['gained'])} · lost {len(row['lost'])}")
