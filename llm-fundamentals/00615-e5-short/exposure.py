"""Count changed observations and verify exact output parity on unchanged histories."""
from collections import Counter, defaultdict
import os
from pathlib import Path
import sys

from e5_memory.audit import FLAT, load, log, require, save
from e5_memory.flat import key
from e5_memory.pair_audit import SYSTEMS
from e5_memory.verify_flat import cases


def count(index, text):
    i, j = index[key("passage: " + text)]
    return j-i


def measure(old, sources, out, long_flat, long_pairs):
    before = load(old/"index.json")
    after = load(Path(os.environ["E5_CACHE"])/"index.json")
    unchanged = set()
    counts = defaultdict(Counter)
    for panel in ("local", "public", "fixed"):
        for ds, size, case in cases(panel, sources):
            changed = False
            for i, text in enumerate(case.records, 1):
                a, b = count(before, text), count(after, text)
                counts[ds].update(records=1, old=a, new=b, changed=int(a != b))
                if ds == "longmemeval" and i in case.queries[0].support:
                    counts[ds].update(gold=1, changed_support=int(a != b),
                                      old_support=a, new_support=b)
                changed |= (a,b) != (1,1)
            if not changed:
                unchanged.add((panel,ds,size,case.id))

    def stable(root, system):
        rows = {}
        for p in ("local", "public", "fixed"):
            for row in log(root/p/"queries.jsonl"):
                history = (p,row["dataset"],row["scale"],row["case"])
                if row["system"] == system and history in unchanged:
                    rows[history+(row["index"],)] = [row[k] for k in
                        ("ranking","reads","candidates","support","at","scores")]
        return rows

    parity = {}
    for system in (FLAT, *SYSTEMS.values()):
        ref = long_flat if system == FLAT else long_pairs
        result = stable(out/("scan" if system == FLAT else "pairs"),system)
        require(result and result == stable(ref,system), ("unchanged history",system))
        parity[system] = len(result)
    save(out/"exposure.json",dict(counts=counts,parity=parity))
    print("Unchanged histories", len(unchanged), "identical query logs per system", parity)


if __name__ == "__main__":
    measure(*map(Path,sys.argv[1:]))
