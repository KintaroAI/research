"""Count questions and actual executions separately. Resample complete wordings."""
from collections import Counter,defaultdict
import random

from memory_concrete_text import ARMS, TARGETS, unanimous
from memory_program_cases import success


def score(rows,cases,runs):
    counts=defaultdict(Counter)
    cells=defaultdict(Counter)
    indx=defaultdict(list)
    word=defaultdict(list)
    for r in rows:
        t=r["target"]
        for arm in ARMS:
            choices=r["decisions"][arm]
            p=unanimous(choices)
            hit=t==p
            indx[t,r["item"]].append((arm,p))
            word[arm,t,r["wording"]].append(hit)
            for label in (arm,arm+"-"+t):
                counts[label].update(n=1,robust=hit,covered=p is not None,wrong=p is not None and not hit,
                    first=choices[0]==t,tie=None in choices,disagree=len(set(choices))>1)
    for (a,t,i),wins in word.items():
        for label in (a,a+"-"+t):
            counts[label].update(templates=1,perfect=all(wins))
    cache={(h["activity"],h["item"],h["condition"]):h["paths"] for h in runs}
    refused=dict(status="uncertain-question",answer=None,steps=[],visits=0,proof=[])
    for c in cases:
        condition=c["condition"]
        paths=cache[c["activity"],c["item"],condition]
        t=c["target"]
        for a,p in indx[t,c["item"]]:
            r=paths.get(p,refused)
            hit=success(c,p,r)
            answer=(r["answer"]==c["gold"] if condition=="valid" else r["status"]==c["status"])
            cells[a+"-"+condition].update(n=1,strict=hit,answered=answer,lucky=answer and not hit,
                abstain=r["answer"] is None,wrong_program=p!=t,record_error=p==t and not hit,
                calls=len(r["steps"]),visits=r["visits"])
    delta={}
    for reference in ("examples","literal"):
        gains=[[sum(word["concrete",t,i])-sum(word[reference,t,i])
                for i in range(counts["concrete-"+t]["templates"])] for t in TARGETS]
        rng=random.Random(6070)
        n=counts["concrete"]["n"]
        samples=sorted(sum(sum(rng.choices(x,k=len(x))) for x in gains)/n for _ in range(5000))
        delta[reference]=[sum(map(sum,gains))/n,samples[124],samples[4875]]
    return dict(language=dict(counts),cells=dict(cells),delta=delta)
