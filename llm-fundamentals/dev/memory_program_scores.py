"""F606 metrics. Language generalization and deployed accuracy have different units."""
from collections import Counter,defaultdict
import random

from memory_program_text import TARGETS,ARMS
from memory_program_cases import success


def common_choice(row,arm):
    left,right=row["decisions"][arm]
    return left if left==right else None


def score(rows, cases, runs):
    cells=defaultdict(Counter)
    language=defaultdict(Counter)
    wording=defaultdict(list)
    index=defaultdict(list)
    for r in rows:
        t=r["target"]
        index[t,r["item"]].append(r)
        for arm in ARMS:
            left,right=r["decisions"][arm]
            joint=common_choice(r,arm)
            key=arm+"-"+t
            hits=joint==t
            words=wording[arm,t,r["wording"]]
            words.append(int(hits))
            time,prop=t.split("-")
            m=dict(n=1,robust=hits,normal=left==t,reverse=right==t,
                   time=all(c and c.split("-")[0]==time for c in (left,right)),
                   property=all(c and c.split("-")[1]==prop for c in (left,right)),
                   change=left!=right,tie=left is None or right is None)
            for k in (arm,key):
                language[k].update(m)
    for (a,t,i),wins in wording.items():
        for k in (a,a+"-"+t):
            language[k].update(templates=1,perfect=all(wins))
    cache={(h["activity"],h["item"],h["condition"]):h["paths"] for h in runs}
    for c in cases:
        condition=c["condition"]
        histories=cache[c["activity"],c["item"],condition]
        t=c["target"]
        for r in index[t,c["item"]]:
            for a in ARMS:
                p=common_choice(r,a)
                result=histories.get(p,dict(status="tie",answer=None,steps=[],visits=0,proof=[]))
                strict=success(c,p,result)
                answered=result["answer"]==c["gold"] if condition=="valid" else result["status"]==c["status"]
                m=dict(n=1,strict=strict,answered=answered,lucky=answered and not strict,
                       abstain=result["answer"] is None,wrong_program=p!=t,
                       record_error=p==t and not strict,calls=len(result["steps"]),visits=result["visits"])
                for k in (a+"-"+condition,a+"-"+condition+"-"+t):
                    cells[k].update(m)
    diffs=[]
    for t in TARGETS:
        by_word=[]
        for i in range(language["examples-"+t]["templates"]):
            yes=wording["examples",t,i]
            no=wording["definitions",t,i]
            by_word.append(sum(yes)-sum(no))
        diffs.append(by_word)
    total=language["examples"]["n"]
    rng=random.Random(6060)
    boot=sorted(sum(sum(rng.choices(xs,k=len(xs))) for xs in diffs)/total for _ in range(5000))
    delta=[sum(map(sum,diffs))/total,boot[124],boot[4875]]
    return dict(language=dict(language),cells=dict(cells),delta=delta)
