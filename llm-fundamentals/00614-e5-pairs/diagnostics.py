"""F614 LongMemEval failure analysis. Rebuild summaries only after the rankings are fixed."""
from collections import Counter
import os
from pathlib import Path
import sys

import numpy as np

from memory_eval import longmemeval, public
from e5_memory.audit import FLAT, log, require, save
from e5_memory.flat import cache, dot
from e5_memory.model import digest
from e5_memory.pairs import Pairs
from e5_memory.pair_audit import SYSTEMS, DEEP
from siblings import reference


def trace(system, case, scored, visited):
    q, = case.queries
    for record in case.records[:q.at]:
        system.observe(record)
    system.flush()
    reply = system.ask(q.text, 4)
    require(all(scored[k] == v for k, v in reply.items()), "pair replay changed")
    cue, = system.bank.get(q.text, True)
    order = np.lexsort((system.first, -dot(system.summaries, cue)))
    owners = system.owners[system.order]
    blocks = [set(map(int, owners[i:i+2])) for i in range(0, len(owners), 2)]
    require(set().union(*(blocks[i] for i in order[:8])) == set(visited), "different candidates")
    # Gold is used only to measure the fixed summary ranking after the lookup.
    required = set(q.support)
    first = {}
    for i, block in enumerate(order, 1):
        for addr in required.intersection(blocks[block]):
            first.setdefault(addr, i)
    require(set(first) == required, "missing original source")
    return dict(first_cover=max(first.values(), default=None),
                summaries=len(blocks), double=len(owners)//2,
                same_owner=sum(len(pair) == 1 for pair in blocks[:len(owners)//2]),
                opened=len(visited))


def run(flat, deep, out, sources):
    source = "longmemeval/longmemeval_s_cleaned.json"
    require(digest(sources/source) == public.FILES[source], "wrong source")
    bank = cache(os.environ["E5_CACHE"])
    base = reference(flat, FLAT)
    before = {a:reference(deep, s) for a, s in DEEP.items()}
    after = {a:reference(out, s) for a, s in SYSTEMS.items()}
    visits = {(x["system"], x["case"]):x["visited"] for x in log(out/"public"/"visited.jsonl")
              if x["dataset"] == "longmemeval"}
    counts = {a:Counter() for a in SYSTEMS}
    rows = []
    for case in longmemeval.load(sources/source):
        q, = case.queries
        key = ("longmemeval", "mixed", case.id, 1)
        old = base.pop(key)
        success = bool(old["scores"].get("all"))
        for arm, plugin in SYSTEMS.items():
            deep_win = bool(before[arm].pop(key)["scores"].get("all"))
            row = after[arm].pop(key)
            win = bool(row["scores"].get("all"))
            info = trace(Pairs(bank, arm), case, row, visits.pop((plugin, case.id)))
            c = counts[arm]
            c.update({k:v for k, v in info.items() if k != "first_cover"})
            c["cases"] += 1
            if success:
                n = len(q.support)
                c["flat_wins"] += 1
                c["recovered"] += int(win and not deep_win)
                c["dropped"] += int(deep_win and not win)
                c["kept"] += int(win)
                c[f"n{n}"] += 1
                c[f"kept{n}"] += int(win)
                for limit in (4, 8, 10, 16, 32):
                    c[f"coverage{limit}"] += int(info["first_cover"] <= limit)
                if not win:
                    c["loss_full"] += int(len(row["ranking"]) == 4)
                    c["loss_upstream"] += int(info["first_cover"] > 8)
            rows.append(dict(**info, arm=arm, case=case.id, support_count=len(q.support),
                             flat=success, deep=deep_win, pair=win))
    require(not base and not visits and not any(before.values()) and not any(after.values()),
            "unmatched diagnostics")
    for arm, c in counts.items():
        require((c["cases"], c["flat_wins"]) == (500, 392), "eligibility")
        require(c["coverage8"] + c["loss_upstream"] == 392, "coverage mismatch")
        print(arm, dict(c))
    save(out/"diagnostics.json", dict(totals=counts, cases=rows))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
