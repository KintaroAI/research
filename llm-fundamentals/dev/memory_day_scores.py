"""F599. Count both correct answers and paths on exactly the same cases."""
import math
import numpy as np

from memory_days import check_event
from memory_route import FITS


def hit(answer,gold):
    if answer is None:
        return False
    a,b = answer["logits"]
    assert math.isfinite(a) and math.isfinite(b)
    return b>a if gold else a>b


def fixtures():
    e = dict(name="Alice",days=[1,0],cities=["Paris","Berlin"])
    check_event(e,0,"Berlin","Alice",7,7)
    for wrong in [(1,"Berlin","Alice",7,7),(0,"Berlin","Bob",7,7),(0,"Berlin","Alice",4,7)]:
        try:
            check_event(e,*wrong)
        except AssertionError:
            continue
        raise AssertionError("accepted invalid record")
    assert hit({"logits":[1,2]},1) and not hit({"logits":[1,1]},0)
    assert not hit(None,1)
    return 5


def delta(x,y):
    diff = x.astype(float)-y
    draws = np.random.default_rng(5990).choice(diff,(5000,len(diff))).mean(1)
    return [float(diff.mean()),*np.quantile(draws,[.025,.975]).tolist()]


def summarize(rows,cases):
    opposite = [r["order_a"]!=r["order_b"] for r in rows[::8]]
    scores, groups, strict, correct = {}, {}, {}, {}
    for arm in cases[0]["refs"]:
        answers = [c["answers"][arm] for c in cases]
        answered = [a for a in answers if a is not None]
        ok = correct[arm] = np.array([hit(a,c["gold"]) for a,c in zip(answers,cases,strict=True)])
        top = np.array([a is not None and a["top"]==c["cities"][c["gold"]]
                        for a,c in zip(answers,cases,strict=True)])
        exact = []
        for c in cases:
            r = rows[c["i"]]
            j = r["refs"]["peak"]
            if j is None and arm.endswith("_retry"):
                j = r["refs"]["literal"]
            valid = j==r["truth"] or arm in ("oracle","wide_oracle")
            exact.append(valid and c["refs"][arm]==c["truth"])
        good = ok & exact
        all_ok = groups[arm] = ok.reshape(-1,32).all(1)
        all_good = strict[arm] = good.reshape(-1,32).all(1)
        scores[arm] = dict(rows=int(ok.sum()),top=int(top.sum()),count=len(answered),
                           positions=sum(a["positions"] for a in answered),paths=sum(exact),
                           groups=int(all_ok.sum()),strict=int(good.sum()),complete=int(all_good.sum()),
                           opposite=int(all_good[opposite].sum()),strict_top=int((top & exact).sum()),
                           top_complete=int((top & exact).reshape(-1,32).all(1).sum()))
    first,owners = {},{}
    for arm in rows[0]["first"]:
        valid = np.array([r["first"][arm]==r["names"][r["gold"]] for r in rows])
        owners[arm] = valid.reshape(-1,8).mean(1)
        first[arm] = dict(n=len(valid),correct=int(valid.sum()),
                          emitted=sum(r["first"][arm] is not None for r in rows))
        if arm in FITS:
            p = np.array([r["probabilities"][arm] for r in rows if r["first"][arm] is not None])
            conf = p.max(1)
            sign = 2*valid[[r["first"][arm] is not None for r in rows]].astype(float)-1
            first[arm].update(confidence=float(conf.mean()),margin=float(((2*conf-1)*sign).mean()),
                              confident=int((conf>=.9).sum()))
    refreshed,old = correct["teacher"],correct["stale"]
    gains = {k:delta(groups["teacher"],groups[k]) for k in ("stale","unrelated","recent","wide","wide_oracle")}
    tests = {}
    if "student" in owners:
        for metric,values in [("owner",owners),("strict",strict)]:
            tests[metric] = {k:delta(values["student"],values[k]) for k in ("teacher","fixed","position")}
            shuffled = np.mean([values[k] for k in FITS[1:]],axis=0)
            tests[metric]["shuffled"] = delta(values["student"],shuffled)
    return dict(scores=scores,owners=first,gains=gains,tests=tests,opposite=sum(opposite),
                repaired=int((refreshed & ~old).sum()),broken=int((old & ~refreshed).sum()))
