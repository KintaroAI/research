"""Locate the first wrong binding in a persisted F595 conclusion. No model calls."""
from pathlib import Path
import sys
import json
from collections import Counter


def hit(r,k):
    scores=r["arms"][k]["logits"]
    return scores[r["gold"]]>scores[1-r["gold"]]


def trace(path):
    old=json.loads((path/"old.json").read_text())
    rows=json.loads((path/"rows.json").read_text())
    arm_changes=Counter()
    outcomes=Counter()
    sides=Counter()
    assert len(rows)==8192 and len(old)==1024
    for i,case in enumerate(old):
        for j,entry in enumerate(case["sweep"]):
            answer=case["names"][j^case["order_a"]^case["b"]]
            assert answer==entry["owner"]
            sides[("equal" if case["order_a"]==case["order_b"] else "opposite",
                   "correct" if entry["top"]==answer else "miss")]+=1
    for row in rows:
        r=old[row["ref"]]
        j=row["q"]^r["order_a"]^r["a"]
        y=r["sweep"][j]
        assert y["owner"]==r["names"][row["gold"]^row["c"]]
        first=y["top"]==y["owner"]
        other=r["sweep"][1-j]
        second=other["top"]==other["owner"]
        case="both" if first and second else ("queried" if first else ("other" if second else "neither"))
        outcomes[case,"rows"]+=1
        for arm in ("soft","hard","oracle"):
            outcomes[case,arm]+=hit(row,arm)
        arm_changes[hit(row,"soft"),hit(row,"hard")]+=1
        assert hit(row,"oracle")==hit(row,"cosine")
        assert row["arms"]["oracle"]["top"]==row["arms"]["cosine"]["top"]
    print("Different oracle vs cosine records",sum(r["arms"]["oracle"]!=r["arms"]["cosine"] for r in rows))
    print("Owner top by color order",sorted(sides.items()))
    print("By first-stage correctness",sorted(outcomes.items()))
    print("Soft and hard outcome",sorted(arm_changes.items()))


if __name__=="__main__":
    trace(Path(sys.argv[1]))
