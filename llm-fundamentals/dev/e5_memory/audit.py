"""F612. Pair frozen search against F611, with the original and damaged cues."""
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

import numpy as np
from memory_eval import probes
from memory_eval.compare import paired
from .flat import Flat, cache
from .inputs import damaged

FLAT = "../dev/e5_memory/flat.py"


def require(ok, where):
    if not ok:
        raise ValueError(where)


def load(path):
    return json.loads(path.read_text())


def log(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def bootstrap(gained, lost, n):
    # Paired resampling of individual questions. No generalization beyond this input.
    samples = np.random.default_rng(612).multinomial(n, [gained/n, lost/n, 1-(gained+lost)/n], 20000)
    return np.quantile((samples[:,0]-samples[:,1])/n, [.025,.975]).tolist()


def compare(base, new, name, other, panel):
    comparison = paired(base/panel, name, other, new/panel, "em_all" if panel=="copy" else "all")
    for row in comparison["results"]:
        if row["dataset"] == "musique":
            row["paired_interval"] = bootstrap(len(row["gained"]),len(row["lost"]),row["n"])
    save(new/panel/"paired.json", comparison)
    return [{**x, "gained":len(x["gained"]), "lost":len(x["lost"])} for x in comparison["results"]]


def damaged_check(root, factory, rows):
    records = {r["case"]:r for r in rows}
    counts = defaultdict(lambda:dict(n=0, intact=0, damaged=0, gained=0, lost=0))
    details = []
    for case, other in damaged(root):
        system = factory()
        for record in case.records:
            system.observe(record)
        system.flush()
        q, = case.queries
        intact = system.ask(q.text,4)["ranking"]
        wrong = system.ask(other,4)["ranking"]
        require(intact == records[case.id]["ranking"], "intact replay")
        a, b = q.support[0] in intact, q.support[0] in wrong
        c = counts[q.at]
        for field, val in zip(c, (1,a,b,a and not b,b and not a)):
            c[field] += int(val)
        details.append(dict(case=case.id, at=q.at, support=q.support, ranking=intact, swapped=wrong))
    return dict(counts=dict(counts), cases=details)


def fixtures():
    class Bank:
        keys = np.eye(4,768,dtype=np.float32)
        def get(self, name, query=False):
            return self.keys[name]

    system = Flat(Bank())
    def rank_at():
        return system.ask([0],4)["ranking"]
    require(rank_at() == [], "empty prefix")
    system.observe([2,0])
    system.observe([1])
    system.flush()
    require(rank_at()==[1,2], "late chunk")
    system.observe([0])
    system.flush()
    require(rank_at()==[1,3,2], "duplicate address")
    require(system.ask([1],4)["ranking"][0]==2, "swapped key")
    # Same literal question occurs at three different cutoffs, no future rows returned.
    case, = probes.build("revisions",16,610)
    from memory_eval.run import evaluate
    from .flat import create
    _, rows = evaluate(case, "revisions", 16, FLAT, create, None, 4)
    require(all(max(r["ranking"],default=0) <= r["at"] for r in rows), "future")
    require(all(r["scores"]["all"] for r in rows if r["support"]), "literal evidence not reached")
    case, = probes.build("bridges",16,610)
    _, rows = evaluate(case, "bridges",16, FLAT,create,None,4)
    require(rows[1]["scores"]["all"], "literal cue")
    from memory_eval.example import answer
    from memory_eval.systems import system as baseline
    case, = probes.build("mqar",16,610)
    _, real = evaluate(case, "mqar",16,FLAT,create,answer,4)
    _, empty = evaluate(case,"mqar",16,"empty",baseline("empty",610),answer,4)
    require(len(real)==8 and all(row["scores"]["refused"] for row in empty), "copy readout")
    require(all(r["scores"]["em"]==r["scores"]["all"] for r in real), "mismatched copy")
    print("MQAR test", sum(r["scores"]["em"] for r in real), "copies with real vectors, 0 with empty.")
    print("Visible cutoffs, changed facts, literal cue, damage, duplicates and late chunk passed.")


def summarize(out, ref, root):
    bank = cache(os.environ["E5_CACHE"])
    data = {panel:compare(ref, out, "notebook", FLAT, panel)
            for panel in ("local","public","copy","fixed")}
    damage = damaged_check(root,lambda:Flat(bank),log(out/"fixed"/"queries.jsonl"))
    save(out/"swaps.json",damage)
    data["damage"] = damage["counts"]
    save(out/"summary.json",data)
    for row in data["public"] + data["fixed"]:
        print(row)
    print("Cue control", data["damage"])


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        fixtures()
    else:
        summarize(*map(Path,sys.argv[1:]))
