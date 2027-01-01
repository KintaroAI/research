"""Rebuild F611 rankings in memory. Share input loaders and the ignored-word list.

No SQLite, model, production search or scorer. Use verify.py for aggregate and
timing checks. Candidate coverage counts original records before ranking chunks.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from math import log, sqrt
from pathlib import Path
import random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dev"))
from memory_eval import probes, public
from reading_index import SKIP


def words(text, limit):
    seen = {}
    for match in re.finditer("[a-z]{3,}", text.casefold()):
        word = match[0]
        if len(word) > 48 or word in SKIP:
            continue
        if len(word) > 4 and word[-1] == "s" and word[-2] not in "siu":
            word = word[:-1]
        seen[word] = None
        if len(seen) == limit:
            break
    return list(seen)


def search(records, question):
    """Materialize just the posting lists needed for this visible prefix."""
    cue = set(words(question, 96))
    chunks, single, pairs = [], defaultdict(list), defaultdict(list)
    for owner, record in enumerate(records, 1):
        for offset in range(0, len(record), 8192):
            part = record[offset:offset+8192]
            if part.strip():
                keys = words(part, 192)
                for w in cue.intersection(keys):
                    single[w].append(len(chunks))
                chunks.append((owner, keys))

    ordered = sorted(single, key=lambda w: (len(single[w]), w))
    head = ordered[:12]
    for i, (_, keys) in enumerate(chunks):
        for pair in combinations(sorted(set(head).intersection(keys[-24:])), 2):
            pairs[pair].append(i)

    # Pairs can spend half the reads. Singles use everything left.
    budget = sum(min(16, len(single[w])) for w in head)
    candidates, spent = set(), 0
    pair_order = sorted(pairs, key=lambda pair: (len(pairs[pair]), pair))
    for source, keys, limit in ((pairs, pair_order, budget // 2), (single, head, budget)):
        for key in keys:
            posting = source[key]
            n = min(16, len(posting), limit - spent)
            if not n:
                break
            spent += n
            candidates.update(posting[(2*j+1)*len(posting)//(2*n)] for j in range(n))

    weights = {w: (1 + log((len(chunks)+1)/(len(single[w])+1)))**2 for w in ordered}

    def rank(i):
        keys = chunks[i][1]
        return sum(weights[w] for w in ordered if w in keys) / sqrt(max(16, len(keys))), i

    top = sorted(candidates, key=rank, reverse=True)[:32]
    ranked = list(dict.fromkeys(chunks[i][0] for i in top))[:4]
    owners = {chunks[i][0] for i in candidates}
    eligible = {chunks[i][0] for posting in single.values() for i in posting}
    return ranked, spent, len(candidates), owners, eligible


def cases(panel, sources):
    if panel == "public":
        yield from public.cases(sources)
        return
    for family in (("mqar",) if panel == "copy" else probes.FAMILIES):
        for size in (16, 256, 4096):
            for case in probes.build(family, size, 610):
                yield family, size, case


def require(ok, where):
    if not ok:
        raise ValueError(f"mismatch at {where}")


def read_log(path, fields):
    rows = {}
    with path.open(encoding="utf-8") as data:
        for row in map(json.loads, data):
            key = tuple(row[field] for field in fields)
            require(key not in rows, (path, key, "duplicate"))
            rows[key] = row
    return rows


def replay(folder, sources):
    panel = folder.name
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    fields = ("system", "dataset", "case")
    histories = read_log(folder / "histories.jsonl", fields)
    rows = read_log(folder / "queries.jsonl", fields + ("index",))
    total = len(rows)
    counts, inputs, seeds = defaultdict(Counter), [], random.Random(610)
    systems = ("notebook", "empty") if panel == "copy" else ("notebook", "recent", "random")
    for dataset, scale, case in cases(panel, sources):
        inputs.append([dataset, scale, case.digest()])
        sizes = [0] + [len(body.encode()) for body in case.records]
        rng = random.Random(seeds.getrandbits(64))
        for system in systems:
            h = histories.pop((system, dataset, case.id))
            require((h["scale"], h["records"], h["raw_bytes"]) ==
                    (scale, len(case.records), sum(sizes)), (case.id, system, "history"))
        for index, q in enumerate(case.queries, 1):
            ranked, reads, proposed, owners, eligible = search(case.records[:q.at], q.text)
            rankings = dict(notebook=ranked, empty=[], recent=list(range(q.at, max(0, q.at-4), -1)),
                            random=rng.sample(range(1, q.at+1), min(q.at, 4)))
            missing = [i for i in q.support if i not in eligible] if q.support else None
            for system in systems:
                key = system, dataset, case.id, index
                row, found = rows.pop(key), rankings[system]
                require((row["scale"], row["group"], row["at"], row["support"], row["zero_overlap"]) ==
                        (scale, q.group, q.at, list(q.support), missing), (key, "input"))
                require(row["ranking"] == found and row["returned_bytes"] == sum(sizes[i] for i in found),
                        (key, "ranking or bytes"))
                if system == "notebook":
                    require((row["reads"], row["candidates"]) == (reads, proposed), (key, "postings"))
                if panel == "copy":
                    answer = next((case.records[i-1].split()[1] for i in found
                                   if case.records[i-1].split()[0] == q.text), None)
                    require(row["answer"] == answer, (key, "copy"))
            if q.support:
                stats = counts[dataset, scale]
                stats["eligible"] += 1
                stats["overlap"] += not missing
                stats["candidates"] += set(q.support) <= owners
                stats["fit"] += len(q.support) <= 4 and set(q.support) <= owners
                stats["all@4"] += set(q.support) <= set(ranked)
    digest = sha256(json.dumps(inputs, separators=(",", ":")).encode()).hexdigest()
    require(not histories and not rows and report["k"] == 4 and report["digest"] == digest,
            (panel, "coverage, depth or input digest"))
    print(f"{panel} replayed {total} responses")
    print("dataset scale eligible overlap candidates fit all@4")
    for group, stats in counts.items():
        print(*group, *(stats[k] for k in ("eligible", "overlap", "candidates", "fit", "all@4")))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 -B replay.py OUT SOURCES")
    try:
        for name in ("local", "copy", "public"):
            replay(Path(sys.argv[1]) / name, Path(sys.argv[2]))
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        sys.exit(f"F611 replay failed: {exc}")
