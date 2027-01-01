"""Post hoc. Which F615 winning windows of now-missing sessions made it through ABCD?"""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from memory_eval.longmemeval import load
from e5_memory.audit import log, require, save
from e5_memory.flat import dot, rank
from e5_memory.pairs import select
from e5_memory.quads import system


def index(folder, arm, family):
    plugin = f"../dev/e5_memory/{family}_{arm.lower()}.py"
    return {r["case"]:r for r in log(folder/"public/queries.jsonl")
            if r["system"] == plugin and r["dataset"] == "longmemeval"}


def trace(reader, cue, old, new):
    q, = reader.bank.get(cue, True)
    scores = dot(reader.summaries, q)
    before = select(scores, reader.first, reader.width)
    upper = select(dot(reader.messages, q), reader.minimum, reader.limit)
    allowed = np.flatnonzero(np.isin(np.arange(len(scores))//2, upper))
    after = allowed[select(scores[allowed], reader.first[allowed], reader.width)]
    # A still-available top-eight pair cannot be displaced by pruning.
    require(set(before).intersection(allowed) <= set(after), "non-monotone pair selection")
    old_ids = reader.leaves(before)
    for pairs, row in ((before, old), (after, new)):
        ids = reader.leaves(pairs)
        require(rank(ids, dot(reader.keys[ids],q), reader.owners,4) == row["ranking"],
                ("ranking", row["case"]))
    missing = sorted(set(old["support"])-set(new["ranking"]))
    require(missing, "expected lost source")
    upper_ids = reader.leaves(allowed)
    result = []
    for address in missing:
        prior = old_ids[reader.owners[old_ids] == address]
        prior_scores = dot(reader.keys[prior], q)
        best = prior[prior_scores == max(prior_scores)]
        result.append(dict(address=address, source_present=bool(address in reader.owners[upper_ids]),
                           best_window_present=bool(np.isin(best,upper_ids).any()),
                           prior_window_present=bool(np.isin(prior,upper_ids).any())))
    return result


def run(out, ref, source):
    record = {}
    for arm in ("Time","Group"):
        old, new = index(ref/"pairs", arm, "pair"), index(out, arm, "quad")
        require(old.keys() == new.keys() and len(old) == 500, "unpaired history")
        lost = {k for k in old if old[k]["scores"].get("all") and not new[k]["scores"]["all"]}
        details = {}
        for case in load(source/"longmemeval/longmemeval_s_cleaned.json"):
            if case.id in lost:
                cue, = case.queries
                reader = system(arm)
                for text in case.records[:cue.at]:
                    reader.observe(text)
                reader.flush()
                details[case.id] = trace(reader, cue.text, old[case.id], new[case.id])
        require(details.keys() == lost, "incomplete losses")
        counts = Counter()
        for missing in details.values():
            counts["lost_queries"] += 1
            counts["missing_addresses"] += len(missing)
            for field in ("source_present","prior_window_present","best_window_present"):
                counts[field] += int(all(r[field] for r in missing))
        print(arm, dict(counts), flush=True)
        record[arm] = dict(counts=counts, queries=details)
    save(out/"lost_windows.json",record)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
