"""Separate what was retrieved from what could be answered."""
from collections import Counter, defaultdict
import random

from memory_choice_cases import VALID, KINDS, stamp_match


def metrics(row):
    trace, choices = row["trace"], row["choices"]
    tied = any(c["action"] is None for c in choices)
    sufficient = stamp_match(row, trace)
    exact = sufficient and len(trace) == (3 if row["kind"] in ("middle","city") else 2)
    gold = row["gold"]
    correct = row["selected"]["answer"] == gold
    strict = sufficient and correct and not tied
    oracle = row["supplied"]["answer"] == gold
    early = not sufficient and any(c["action"]=="finish" for c in choices)
    same = row["selected"]["answer"] == "Unknown"
    return dict(n=1, sufficient=int(sufficient), exact=int(exact), answer=int(correct),
                strict=int(strict), supplied=int(oracle), off=int(row["off"]["answer"]==gold),
                scripted=int(row.get("scripted")==gold), unknown=int(same),
                lucky=int(correct and not strict), miss=int(not sufficient), early=int(early),
                invalid=int(tied), misread=int(sufficient and not correct),
                fixed=int(oracle and not strict), harm=int(strict and not oracle),
                lookups=len(trace), visits=sum(t["visits"] for t in trace),
                decisions=len(choices), constrained=sum(c["raw"] != c["letter"] for c in choices),
                positions=sum(c["width"] for c in choices)+row["selected"]["width"],
                oracle_positions=row["supplied"]["width"], off_positions=row["off"]["width"])


def report(rows):
    cells = defaultdict(Counter)
    pairs = defaultdict(list)
    for row in rows:
        m = metrics(row)
        pairs[row["family"],row["pair"]].append((row["kind"],m))
        for key in (row["kind"], "valid" if row["kind"] in VALID else "adverse", row["family"]+"-"+row["kind"]):
            cells[key].update(m)
    assert set(KINDS) <= set(cells)
    assert all(cells[g]["n"] == len(rows)//6 for g in KINDS)
    by_family = defaultdict(Counter)
    paired = defaultdict(Counter)
    for (family,i),data in sorted(pairs.items()):
        assert Counter(kind for kind,_ in data)==Counter({kind:4 for kind in KINDS})
        valid = [m for k,m in data if k in VALID]
        by_family[family].update(dict(n=1,**{key:int(all(m[key] for m in valid))
                     for key in ("answer","strict","sufficient","supplied","scripted","off")}))
        for m in valid:
            paired[i].update(m)
    assert all(r["n"]==32 for r in paired.values())
    rng = random.Random(6040)
    deltas = {}
    for a,b in [("strict","supplied"),("answer","off"),("strict","scripted")]:
        d = [(r[a]-r[b])/32 for r in paired.values()]
        boot = sorted(sum(rng.choices(d,k=len(d)))/len(d) for _ in range(5000))
        deltas[f"{a}-{b}"] = [sum(d)/len(d),boot[124],boot[4875]]
    return dict(cells=dict(cells),complete=dict(by_family),deltas=deltas)
