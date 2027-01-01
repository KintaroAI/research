"""Post hoc decomposition of F612 gains by the original lexical candidate pool."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00611-associative-memory"))
from replay import search
from memory_eval import public
from e5_memory.audit import FLAT, require, log, save


def coverage(ref, out, sources):
    def rows(path, system):
        return {r["case"]: r for r in log(path/"public"/"queries.jsonl")
                if r["system"] == system and r["dataset"] == "musique"}
    left = rows(ref, "notebook")
    right = rows(out, FLAT)
    result = {group: Counter() for group in ("complete", "missed", "no_term")}
    for dataset, _, case in public.cases(sources):
        if dataset != "musique":
            continue
        a, b = left.pop(case.id), right.pop(case.id)
        q, = case.queries
        ranked, reads, count, owners, eligible = search(case.records[:q.at], q.text)
        require((ranked, reads, count) == (a["ranking"], a["reads"], a["candidates"]), case.id)
        support = set(q.support)
        group = "complete" if support <= owners else "missed" if support <= eligible else "no_term"
        old, new = support <= set(ranked), support <= set(b["ranking"])
        result[group].update(n=1, notebook=int(old), flat=int(new), gained=int(new and not old),
                             lost=int(old and not new))
    require(not left and not right, "incomplete join")
    save(out/"coverage.json", result)
    print(result)


if __name__ == "__main__":
    coverage(*map(Path, sys.argv[1:]))
