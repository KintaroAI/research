"""Audit the three F611 logs without importing the suite or rerunning retrieval."""

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import sys


SIZES = (16, 256, 4096)
SYSTEMS = {"notebook", "recent", "random"}
LOCAL = {
    "mqar": {"binding": 8},
    "bridges": {"indirect": 1, "literal": 1},
    "revisions": dict.fromkeys(("not-yet", "original", "updated", "historical", "unchanged", "missing"), 1),
    "chains": {"2-hop": 1, "3-hop": 1, "4-hop": 1},
    "constraints": {"implicit": 2},
}
PUBLIC = {
    ("nolima", 16): {"onehop": 32, "twohop": 20, "twohop2": 6},
    ("nolima", 256): {"onehop": 32, "twohop": 20, "twohop2": 6},
    ("musique", "mixed"): {"2-hop": 1252, "3-hop": 760, "4-hop": 405},
    ("longmemeval", "mixed"): {
        "abstention": 30, "temporal-reasoning": 127, "multi-session": 121, "knowledge-update": 72,
        "single-session-user": 64, "single-session-assistant": 56, "single-session-preference": 30,
    },
    ("locomoplus", "mixed"): {
        "causal-interrupted": 96, "goal-interrupted": 95, "state-interrupted": 93, "value-interrupted": 84,
        "causal-adjacent": 5, "goal-adjacent": 5, "state-adjacent": 7, "value-adjacent": 16,
    },
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def grouped(rows, *fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[f] for f in fields)].append(row)
    return groups


def matched(rows, systems, fields, shared):
    for key, batch in grouped(rows, *fields).items():
        require(Counter(r["system"] for r in batch) == Counter(systems), f"{key} system coverage")
        for name in shared:
            require(all(r[name] == batch[0][name] for r in batch), f"{key} unmatched {name}")


def binding(size, source):
    """Recover the value for this source from the seed, independently of the answer log."""
    rng = random.Random(610)
    half = max(4096, 2 * size)
    rng.sample(range(1, half), 8)  # keys
    value = rng.sample(range(half, 2 * half), 8)[source - 1]
    # All values in the three planned vocabularies need three little-endian base-26 letters.
    return "tok" + "".join(chr(97 + value // div % 26) for div in (1, 26, 676)) + "x"


def audit_query(row, rng, copy):
    system, at, label = row["system"], row["at"], row["group"]
    need, ranked = row["support"], row["ranking"]
    where = (system, row["dataset"], row["case"], row["index"])
    for values in (need, ranked):
        require(isinstance(values, list) and all(type(i) is int and 1 <= i <= at for i in values)
                and len(values) == len(set(values)), f"{where} invalid positions")
    require(len(ranked) <= 4 and row["over_budget"] is (len(need) > 4), f"{where} budget")
    require((not need) == (label in {"abstention", "missing", "not-yet"}), f"{where} missing target")
    absent = row["zero_overlap"]
    if need:
        require(isinstance(absent, list) and set(absent) <= set(need), f"{where} overlap labels")
        if system == "notebook":
            require(set(absent).isdisjoint(ranked), f"{where} lexical retrieval without a shared term")
    else:
        require(absent is None, f"{where} unscored overlap")
    if row["dataset"] == "nolima-fixed":
        require(absent == need and need[0] <= 16, f"{where} isolated sentence")
    if label.endswith("-hop"):
        require(len(need) == int(label[0]), f"{where} hop count")
    if row["dataset"] == "locomoplus":
        require(need == [need[0], need[0]+1] and (need[-1] == at) == label.endswith("-adjacent"),
                f"{where} cue pair")
    if system == "recent":
        require(ranked == list(range(at, max(0, at-4), -1)), f"{where} recency control")
    if system == "random":
        require(ranked == rng.sample(range(1, at+1), min(4, at)), f"{where} random control")
    if system == "empty":
        require(not ranked, f"{where} empty control")

    hits = [i for i, pos in enumerate(ranked, 1) if pos in need]
    scores = {"empty": int(not ranked)}
    if need:
        scores = dict(first=int(1 in hits), any=int(bool(hits)), all=int(len(hits) == len(need)),
                      recall=len(hits)/len(need), rr=1/hits[0] if hits else 0)
    require(("answer" in row) == copy, f"{where} answer coverage")
    if copy:
        target = binding(row["scale"], need[0])
        right = int(row["answer"] == target)
        require(row["answer"] == (target if system == "notebook" else None), f"{where} copy answer")
        require(right == scores["all"], f"{where} unsupported copy")
        scores.update(em=right, refused=int(row["answer"] is None), em_all=right)
        if right:
            scores["em_when_all"] = 1
    require(scores == row["scores"], f"{where} expected {scores}, got {row['scores']}")
    require(0 <= row["retrieval_ms"] <= row["query_ms"] and math.isfinite(row["query_ms"]),
            f"{where} latency")


def aggregate(summary, rows, where):
    require(summary["queries"] == len(rows), f"{where} query count")
    require(summary["too_many_sources"] == sum(len(r["support"]) > 4 for r in rows), f"{where} budget")
    cutoffs = [r["at"] for r in rows]
    require((summary["min_at"], summary["max_at"]) == (min(cutoffs), max(cutoffs)), f"{where} cutoffs")
    require(summary["overlap_checked"] == sum(bool(r["support"]) for r in rows)
            and summary["missing_word_link"] == sum(bool(r["zero_overlap"]) for r in rows),
            f"{where} overlap counts")
    times = sorted(r["query_ms"] for r in rows)
    require(summary["p50_ms"] == times[(len(times)-1)//2] and summary["p95_ms"] == times[-1-len(times)//20],
            f"{where} quantiles")
    names = {name for r in rows for name in r["scores"]}
    require(set(summary["scores"]) == names, f"{where} metric coverage")
    for name in names | {"returned_bytes", "candidates", "reads"}:
        data, report = ([r["scores"] for r in rows], summary["scores"]) if name in names else (rows, summary)
        values = [d[name] for d in data if name in d]
        if not values:
            require(name not in report, f"{where} spurious {name}")
            continue
        item, total = report[name], math.fsum(values)
        require(item["n"] == len(values) and math.isclose(item["total"], total, rel_tol=1e-12)
                and math.isclose(item["mean"], total / len(values), rel_tol=1e-12),
                f"{where} {name} total, mean or denominator")


def audit(folder, plan, systems, copy=False):
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    require(report["k"] == 4 and report["reader"] == ("../dev/memory_eval/example.py" if copy else None),
            f"{folder} configuration")
    with (folder / "histories.jsonl").open(encoding="utf-8") as stream:
        histories = list(map(json.loads, stream))
    with (folder / "queries.jsonl").open(encoding="utf-8") as stream:
        queries = list(map(json.loads, stream))
    matched(histories, systems, ("dataset", "case"), ("scale", "records", "raw_bytes"))
    matched(queries, systems, ("dataset", "case", "index"),
            ("scale", "group", "at", "support", "zero_overlap"))
    require(len(histories) == report["cases"] * len(systems), f"{folder} case count")
    # Draw in stream order before grouping. NoLiMa interleaves its two archive lengths.
    master = random.Random(610)
    seeds = {(s["dataset"], s["case"]): master.getrandbits(64)
             for s in histories if s["system"] == "random"}
    fields = ("system", "dataset", "scale")
    h = grouped(histories, *fields)
    q = grouped(queries, *fields)
    results = grouped(report["results"], *fields)
    expected = {(system, name, size) for system in systems for name, size in plan}
    require(h.keys() == q.keys() == results.keys() == expected, f"{folder} unexpected systems or datasets")
    for key, summaries in results.items():
        require(len(summaries) == 1, f"{key} duplicate result")
        summary, streams, rows = summaries[0], h[key], q[key]
        _, dataset, size = key
        groups = plan[dataset, size]
        require(Counter(r["group"] for r in rows) == groups, f"{key} subgroup sizes")
        cases = sum(groups.values()) if dataset not in LOCAL else (2 if dataset == "constraints" else 1)
        require(len(streams) == summary["cases"] == cases, f"{key} histories")
        by_case = grouped(rows, "case")
        require(len(by_case) == cases, f"{key} missing queries")
        for stream in streams:
            questions = by_case[stream["case"],]
            n = stream["records"]
            require(questions and (size == "mixed" or size == n), f"{key} unknown case or wrong length")
            if dataset == "mqar":
                require(sorted(r["support"] for r in questions) == [[j] for j in range(1, 9)],
                        f"{key} need one return per binding")
            rng = random.Random(seeds[dataset, stream["case"]]) if key[0] == "random" else None
            previous = 0
            for index, row in enumerate(questions, 1):
                require(type(row["at"]) is int and previous <= row["at"] <= n and row["index"] == index,
                        f"{key} query order or cutoff")
                if dataset not in LOCAL:
                    require(row["at"] == n, f"{key} incomplete public history")
                previous = row["at"]
                audit_query(row, rng, copy)
        for name in ("records", "raw_bytes", "write_ms", "init_ms"):
            require(math.isclose(summary[name], math.fsum(s[name] for s in streams), rel_tol=1e-12),
                    f"{key} {name}")
        require(summary["max_file_bytes"] == max(s["file_bytes"] for s in streams), f"{key} storage")
        aggregate(summary, rows, key)
        require(summary["groups"].keys() == groups.keys(), f"{key} subgroup coverage")
        for (name,), subset in grouped(rows, "group").items():
            aggregate(summary["groups"][name], subset, (key, name))
    print(f"{folder.name} verified {report['cases']} cases and {len(queries)} system responses")
    return {(r["case"], r["index"]): (r["at"], r["support"], r["ranking"])
            for r in queries if r["system"] == "notebook" and r["dataset"] == "mqar"}


def verify(root):
    local = {(name, n): groups for name, groups in LOCAL.items() for n in SIZES}
    original = audit(root / "local", local, SYSTEMS)
    copied = audit(root / "copy", {("mqar", n): LOCAL["mqar"] for n in SIZES}, {"notebook", "empty"}, True)
    require(original == copied, "copy reader changed MQAR cutoffs, support or notebook rankings")
    audit(root / "public", PUBLIC, SYSTEMS)
    fixed = {("nolima-fixed", n): PUBLIC["nolima", n] for n in (16, 256)}
    audit(root / "fixed", fixed, SYSTEMS)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 verify.py OUT")
    try:
        verify(Path(sys.argv[1]))
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        sys.exit(f"F611 verification failed: {exc}")
