"""F626 independent replay from the public JSONL and frozen F612 vectors.

Do not import the ranker, scorer or dataset adapter. Reproduce each complete
ranking from the question and visible strings before consulting its labels.
"""
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import sys
from unicodedata import normalize

import numpy as np


PINNED = {
    "musique": "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b",
    "meta": "0ce282ae8a0500238fc17d068711587fc43765954eef557ecbed5a41317732ee",
    "flat": "c86082f32c4ec2f9fa29730c630ddcd05513b57f939a836917672dc148da15e3",
    "index": "81e56a60454856834f039d1e68c4ef25edf71ac47a25d1fe707abf84a0626cff",
    "vectors": "28496547018ae1233914ca7e2ac384137ac1084ee2c66263ebe9aee7cd6c4652",
}
STOP = set("the of in on a an to at or by and for is it as from with".split())
METHODS = ("Flat", "Question", "Link", "Shift")
CONTROLS = ("Flat", "Question", "Shift")


def require(ok, where):
    if not ok:
        raise ValueError(f"F626 audit mismatch at {where}")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def lines(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def flat_order(question, records, index, vectors):
    """Use a stable per-record maximum, retaining ties in journal order."""
    def span(text):
        return range(*index[sha256(text.encode()).hexdigest()])

    query, = span("query: " + question)
    windows = [span("passage: " + text) for text in records]
    rows = [i for group in windows for i in group]
    scores = (vectors[rows].astype(np.float64) * vectors[query]).sum(axis=1)
    starts = np.cumsum([0] + [len(group) for group in windows[:-1]])
    best = np.maximum.reduceat(scores, starts)
    return (np.argsort(-best, kind="stable") + 1).tolist(), len(rows)


def words(text):
    return re.findall(r"[^\W_]+", normalize("NFKC", text).casefold())


def title(record):
    name, separator, _ = record.partition("\n")
    if not separator:
        return ""
    name = re.sub(r"\s*\([^()]*\)\s*$", "", normalize("NFKC", name))
    tokens = words(name)
    if any(len(token) > 1 and token not in STOP for token in tokens):
        return " ".join(tokens)
    return ""


def replay(question, records, order):
    anchor = order[0]
    names = {i: title(records[i-1]) for i in order}
    first = {}
    for i in order[1:]:
        if names[i] and names[i] != names[anchor]:
            first.setdefault(names[i], i)

    # Padding both strings enforces contiguous, whole-token occurrences.
    cue = " " + " ".join(words(question)) + " "
    body = " " + " ".join(words(records[anchor-1].partition("\n")[2])) + " "
    asked = [i for name, i in first.items() if f" {name} " in cue]
    linked = [i for name, i in first.items() if f" {name} " in body and i not in asked]

    def promote(addresses):
        return [anchor] + sorted(order[1:], key=lambda i: i not in addresses)[:3]

    flat, link = order[:4], promote(linked)
    pool = [i for i in first.values() if i not in flat]
    flags = [i in link for i in pool]
    half = len(flags) // 2
    rotated = flags[-half:] + flags[:-half]
    replacements = iter(i for i, active in zip(pool, rotated) if active)
    shift = [i if i in flat else next(replacements) for i in link]
    ranking = dict(Flat=flat, Question=promote(asked), Link=link, Shift=shift)
    return dict(ranking=ranking, eligible=list(first.values()), asked=asked, linked=linked)


def labels(case):
    """Map official paragraph IDs to actual one-based record addresses."""
    addresses = {p["idx"]: i for i, p in enumerate(case["paragraphs"], 1)}
    gold = [addresses[p["idx"]] for p in case["paragraphs"] if p["is_supporting"]]
    steps = case["question_decomposition"]
    path = [addresses[s["paragraph_support_idx"]] for s in steps]
    require(case["answerable"] and len(addresses) == len(case["paragraphs"])
            and sorted(path) == gold and 2 <= len(gold) <= 4, (case["id"], "source labels"))
    edges = set()
    for j, step in enumerate(steps):
        for ref in re.findall(r"#(\d+)", step["question"]):
            i = int(ref)-1
            require(0 <= i < j, (case["id"], "dependency", ref))
            edges.add((path[i], path[j]))
    return gold, edges


def evidence(gold, rank):
    hits = gold.intersection(rank)
    return dict(all=int(hits == gold), any=int(bool(hits)), first=int(rank[0] in hits))


def check_row(case, row, old, index, vectors):
    key = case["id"]
    records = [p["title"] + "\n" + p["paragraph_text"] for p in case["paragraphs"]]
    order, reads = flat_order(case["question"], records, index, vectors)
    expected = replay(case["question"], records, order)
    expected.update(case=key, order=order, reads=reads)
    require(row.keys() == expected.keys(), (key, "rank file schema"))
    for field, value in expected.items():
        # JSON comparison distinguishes booleans, integer addresses and floats.
        require(json.dumps(row[field], sort_keys=True) == json.dumps(value, sort_keys=True),
                (key, field, row[field], value))

    support, edges = labels(case)
    gold = set(support)
    baseline = order[:4]
    checks = dict(case=key, system="../dev/e5_memory/flat.py", index=1,
                  at=len(records), support=support, group=f"{len(support)}-hop",
                  ranking=baseline, reads=reads, candidates=reads, over_budget=False,
                  returned_bytes=sum(len(records[i-1].encode()) for i in baseline))
    for field, value in checks.items():
        require(old[field] == value, (key, "F612", field))
    scores = {a: evidence(gold, rank) for a, rank in expected["ranking"].items()}
    require("answer" not in old and all(old["scores"][k] == v for k, v in scores["Flat"].items()),
            (key, "F612 evidence"))
    return gold, edges, scores


def recount(public, ranks, reference, index, vectors):
    seen = set()
    groups = Counter()
    totals = {a: Counter(all=0, any=0, first=0) for a in METHODS}
    paired = {a: Counter(gained=0, lost=0, changed_fourth=0, removed_fourth=0,
                         changed_set=0, changed_order=0) for a in CONTROLS}
    dependencies = Counter(edges=0, forward_entrants=0, reverse_entrants=0)
    changes = Counter(outsiders=0, collisions=0, unchanged_shift_set=0)
    reads = addresses = 0
    for case, row, old in zip(public, ranks, reference, strict=True):
        require(case["id"] not in seen, (case["id"], "duplicate case"))
        seen.add(case["id"])
        gold, edges, scores = check_row(case, row, old, index, vectors)
        reads += row["reads"]
        addresses += len(row["order"])
        groups[len(gold)] += 1
        for arm in METHODS:
            totals[arm].update(scores[arm])
        link = row["ranking"]["Link"]
        for arm, pair in paired.items():
            other = row["ranking"][arm]
            delta = scores["Link"]["all"] - scores[arm]["all"]
            pair.update(gained=int(delta == 1), lost=int(delta == -1),
                        changed_fourth=int(link[3] != other[3]),
                        removed_fourth=int(other[3] not in link),
                        changed_set=int(set(other) != set(link)), changed_order=int(other != link))

        flat = set(row["ranking"]["Flat"])
        shift = row["ranking"]["Shift"]
        new = set(link) - flat
        require(len(new) == len(set(shift)-flat) and
                all(i == j for i, j in zip(link, shift) if i in flat), (case["id"], "shift work"))
        changes.update(outsiders=len(new), collisions=len(new.intersection(shift)),
                       unchanged_shift_set=int(set(link) == set(shift)))
        dependencies.update(edges=len(edges),
                            forward_entrants=sum((link[0], i) in edges for i in new),
                            reverse_entrants=sum((i, link[0]) in edges for i in new))

    return dict(cases=len(seen), groups=dict(groups), addresses=addresses, reads=reads,
                non_anchor=addresses-len(seen), totals=totals, paired=paired,
                dependencies=dependencies, shift=changes)


def run(cache, flat, sources, out, spec):
    paths = dict(musique=sources/"musique/musique_ans_v1.0_dev.jsonl",
                 index=cache/"index.json", vectors=cache/"vectors.npy", meta=cache/"meta.json",
                 ranks=out/"ranks.jsonl", summary=out/"summary.json", flat=flat,
                 spec=spec, plan=spec.with_suffix(".md"))
    hashes = {k: digest(v) for k, v in paths.items()}
    for key, expected in PINNED.items():
        require(hashes[key] == expected, (key, "pinned input"))
    task = json.loads(spec.read_bytes())
    require(task["id"] == "memory-links" and hashes["plan"] == task["plan_sha256"], "plan")
    meta = json.loads(paths["meta"].read_bytes())
    require((meta["width"], meta["overlap"]) == (480, 32), "F612 windows")
    summary = json.loads(paths["summary"].read_bytes())
    require(hashes["ranks"] == summary["ranks_sha256"], "saved ranking hash")
    index = json.loads(paths["index"].read_bytes())
    vectors = np.load(paths["vectors"], mmap_mode="r", allow_pickle=False)
    reference = (r for r in lines(flat) if r["dataset"] == "musique")
    result = recount(lines(paths["musique"]), lines(paths["ranks"]), reference, index, vectors)
    require(result["groups"] == {2: 1252, 3: 760, 4: 405}
            and (result["cases"], result["addresses"], result["reads"], result["non_anchor"])
            == (2417, 48315, 48320, 45898), "coverage")
    require(result["totals"]["Flat"]["all"] == 633 and result["totals"]["Flat"]["any"] == 2273,
            "published results")
    require(result["dependencies"]["edges"] == summary["dependencies"]["edges"] == 3987,
            "dependency count")
    for section, fields in (("totals", ("all", "any", "first")), ("paired", ("gained", "lost"))):
        for arm, counts in result[section].items():
            for key in fields:
                require(counts[key] == summary[section][arm][key], (section, arm, key))
    result["sha256"] = hashes
    (out/"audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("F626 verified", result["cases"], "cases", result["reads"], "window scores")


if __name__ == "__main__":
    if len(sys.argv) != 6:
        sys.exit("usage: python -B -m e5_memory.links_audit CACHE FLAT SOURCES OUT SPEC")
    run(*map(Path, sys.argv[1:]))
