"""Depth diagnostic. Open every F613 terminal parent, keeping its exact children."""
from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

from e5_memory.audit import FLAT, load, require
from e5_memory.flat import Flat, cache, dot, rank
from e5_memory.model import digest
from e5_memory.tree import Tree
from e5_memory.tree_audit import SYSTEMS
from e5_memory.verify_flat import DIGESTS
from memory_eval import longmemeval, public
from memory_eval.compare import read


def reference(root, system):
    report, logs = read(root / "public", system)
    require(report["digest"] == DIGESTS["public"] and report["k"] == 4
            and report["reader"] is None, ("wrong panel", system))
    return {k: v for k, v in logs.items() if k[0] == "longmemeval"}


def replay(system, case, q, logs):
    row = logs.pop(("longmemeval", "mixed", case.id, 1))
    for record in case.records[:q.at]:
        system.observe(record)
    system.flush()
    original = system.ask(q.text, 4)
    expected = dict(**original, at=q.at, support=list(q.support), group=q.group)
    require(all(row[k] == v for k, v in expected.items()), ("reference mismatch", case.id))
    return original


def siblings(tree, cue):
    # Tree.flush builds F444 levels. The final map points into the leaf order.
    require(len(tree.path) >= 2, "at least one explicit parent level required")
    summaries = tree.path[-2][1]
    children = tree.path[-1][0]
    scores = dot(summaries, cue)
    keep = np.lexsort((tree.first[-2], -scores))[:8]
    leaves = children[keep].ravel()
    ids = tree.order[leaves[leaves >= 0]]
    ranking = rank(ids, dot(tree.keys[ids], cue), tree.owners, 4)
    singletons = int(np.count_nonzero(children[:, 1] < 0))
    pairs = len(summaries) - singletons
    require(singletons + 2*pairs == len(tree.keys), "leaf coverage")
    return dict(ranking=ranking, visited=np.unique(tree.owners[ids]).tolist(),
                singletons=singletons, pairs=pairs, candidates=len(ids),
                reads=len(summaries) + len(ids))


def measure(row, support, flat, deep):
    gold = set(support)
    def won(r):
        return bool(gold) and gold.issubset(r["ranking"])
    baseline, old, new = won(flat), won(deep), won(row)
    return dict(n=1, eligible=bool(gold), any=bool(gold.intersection(row["ranking"])), all=new,
                flat_wins=baseline, deep_wins=old, retained=baseline and new,
                gained=new and not baseline, lost=baseline and not new,
                recovered_from_deep=baseline and new and not old,
                lost_from_deep=baseline and old and not new,
                lost_before_rank=baseline and not gold.issubset(row["visited"]),
                underfilled=len(row["ranking"]) < 4, distinct_sources=len(row["visited"]),
                singletons=row["singletons"], pairs=row["pairs"], candidates=row["candidates"],
                reads=row["reads"], flat_reads=flat["reads"], deep_reads=deep["reads"])


def analyze(flat, deep, out, sources):
    folder = Path(os.environ["E5_CACHE"])
    require(load(folder / "meta.json") == load(flat / "meta.json"), "wrong vector cache")
    bank = cache(str(folder))
    source = "longmemeval/longmemeval_s_cleaned.json"
    require(digest(sources / source) == public.FILES[source], "LongMemEval source mismatch")
    scan = reference(flat, FLAT)
    trees = {arm: reference(deep, plugin) for arm, plugin in SYSTEMS.items()}
    totals = {arm: Counter() for arm in trees}
    cases = []
    for case in longmemeval.load(sources / source):
        q, = case.queries
        base = replay(Flat(bank), case, q, scan)
        cue, = bank.get(q.text, True)
        item = dict(case=case.id, support=q.support, group=q.group, flat=base["ranking"])
        for arm, logs in trees.items():
            tree = Tree(bank, arm)
            prior = replay(tree, case, q, logs)
            row = siblings(tree, cue)
            item[arm] = dict(row, deep=prior["ranking"])
            totals[arm].update(measure(row, q.support, base, prior))
        cases.append(item)
    require(not scan and not any(trees.values()), "unmatched reference rows")
    for arm, counts in totals.items():
        require((counts["n"], counts["eligible"], counts["flat_wins"]) == (500, 470, 392), arm)
        print(arm, dict(counts))
    with (out / "siblings.json").open("w") as stream:
        json.dump(dict(totals=totals, cases=cases), stream, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    analyze(*map(Path, sys.argv[1:]))
