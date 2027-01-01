"""Post hoc. Which original owner matches a reply to a middle question?"""
from collections import Counter
from pathlib import Path
import json
import sys


def rows(path):
    return [json.loads(s) for s in (Path(path)/"run/rows.jsonl").read_text().splitlines()]


def profile(src, out):
    cases = rows(src)
    results = rows(out)
    counts = {arm: Counter() for arm in results[0]}
    clean = Counter()
    agreement = Counter()
    n = 0
    for i,c in enumerate(cases):
        if c["kind"] != "middle":
            continue
        assert cases[i-2]["kind"]=="initial" and cases[i+1]["kind"]=="current"
        assert cases[i-2]["item"] == c["item"] == cases[i+1]["item"]
        first,middle,last = cases[i-2]["gold"],c["gold"],cases[i+1]["gold"]
        assert len({first,middle,last}) == 3
        roles = {first:"initial",middle:"middle",last:"current","":"tie","Unknown":"unknown"}
        correct = (c["oracle"][1]["value"]==[first,middle]
                   and c["oracle"][2]["value"]==[middle,last])
        for arm,t in results[i].items():
            category = roles.get(t["answer"],"other")
            counts[arm][category] += 1
            if correct and category=="middle":
                clean[arm]+=1
        n += int(correct)
        left, right = results[i]["labels"]["answer"],results[i]["reverse"]["answer"]
        agreement["unchanged"] += int(left==right)
        agreement["both_correct"] += int(left==right==middle)
        agreement["only_labels"] += int(left==middle!=right)
        agreement["only_reverse"] += int(right==middle!=left)
    return dict(original_owners=counts,intact=n,intact_correct=clean,agreement=agreement)


if __name__=="__main__":
    print(json.dumps(profile(*sys.argv[1:]),indent=2))
