"""F614. Qualify both orders, then pair their results with F612 and F613."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from memory_eval.compare import paired
from .audit import damaged_check, load, log, require, save
from .flat import Flat, cache
from .pairs import Pairs
from .tree_audit import SYSTEMS as DEEP, compare
from .verify_flat import DIGESTS, cases

SYSTEMS = {"Time":"../dev/e5_memory/pair_time.py", "Group":"../dev/e5_memory/pair_group.py"}


def setup(flat, deep, sources):
    folder = Path(os.environ["E5_CACHE"])
    require(load(folder/"meta.json") == load(flat/"meta.json"), "F612 cache changed")
    bank = cache(str(folder))
    for panel, expected in DIGESTS.items():
        for prior in (flat, deep):
            ref = load(prior/panel/"report.json")
            require(ref["digest"] == expected and ref["k"] == 4, (prior, panel))
        inputs = []
        seen = set()
        for family, size, case in cases(panel, sources):
            inputs.append([family, size, case.digest()])
            if (family, size) in seen:
                continue
            seen.add((family, size))
            scan = Flat(bank)
            wide = [Pairs(bank, arm, 1 << 24) for arm in SYSTEMS]
            small = [Pairs(bank, arm) for arm in SYSTEMS]
            at = 0
            for q in case.queries:
                for system in [scan] + wide + small:
                    for text in case.records[at:q.at]:
                        system.observe(text)
                    if at != q.at:
                        system.flush()
                at = q.at
                want = scan.ask(q.text, 4)
                n = want["reads"]
                for system in wide + (small if n <= 16 else []):
                    got = system.ask(q.text, 4)
                    require(got == dict(ranking=want["ranking"], candidates=n, reads=n+(n+1)//2),
                            (case.id, at, system.arm, "exhaustive"))
        require(sha256(json.dumps(inputs, separators=(",", ":")).encode()).hexdigest()
                == expected, (panel, "digest"))
        print(panel, len(inputs), "histories. Exhaustive parity on first case per family and size.",
              flush=True)


def summarize(out, flat, deep, sources):
    bank = cache(os.environ["E5_CACHE"])
    data = {}
    for arm, system in SYSTEMS.items():
        data[arm] = {}
        for panel in DIGESTS:
            results = compare(flat, out, panel, arm, system)
            delta = paired(deep/panel, DEEP[arm], system, out/panel,
                           "em_all" if panel == "copy" else "all")
            save(out/panel/(arm.lower()+"_vs_deep.json"), delta)
            for row, d in zip(results, delta["results"], strict=True):
                require(all(row[f] == d[f] for f in ("dataset", "scale", "n", "candidate")), panel)
                row.update(deep=d["baseline"], gained_vs_deep=len(d["gained"]),
                           lost_vs_deep=len(d["lost"]))
                if row["dataset"] == "longmemeval":
                    # F613 also required half the comparisons. F614 isolates quality.
                    del row["met_target"]
                    row["quality_target"] = row["fraction"] >= .90
            data[arm][panel] = results
        rows = (x for x in log(out/"fixed"/"queries.jsonl") if x["system"] == system)
        damage = damaged_check(sources, lambda:Pairs(bank, arm), rows)
        save(out/(arm.lower()+"_swaps.json"), damage)
        data[arm]["damage"] = damage["counts"]
        print(arm, data[arm]["damage"], flush=True)
        print(next(r for r in data[arm]["public"] if r["dataset"] == "longmemeval"))
    save(out/"summary.json", data)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        setup(*map(Path, sys.argv[2:]))
    else:
        summarize(*map(Path, sys.argv[1:]))
