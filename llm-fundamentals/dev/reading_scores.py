"""F608. Aggregate by story, never by token or prompt."""
from collections import Counter,defaultdict
import random

from reading_cases import ARMS,correct,resolve


def paired(gains,seed=6082):
    rng=random.Random(seed)
    n=sum(map(len,gains))
    data=sorted(sum(sum(rng.choices(x,k=len(x))) for x in gains)/n for _ in range(5000))
    return [sum(map(sum,gains))/n,data[124],data[4875]]


def metrics(queries,routes,reads,logs):
    groups=defaultdict(Counter)
    routing=defaultdict(Counter)
    qmap={q["i"]:q for q in queries}
    h={}
    for r in routes:
        i,at=r["i"],r["at"]
        q=qmap[i]
        trace=r["trace"]
        stamp=q["stamp"]
        h[i,at]=r
        one=[x["stamp"] for x in trace["hits"]]
        routing[str(at)].update(n=1,shared=r["shared"],selected=r["selected"],
            visited=stamp in trace["candidates"],top4=stamp in one,top1=stamp in one[:1],
            all4=stamp in r["exhaustive"],all1=stamp in r["exhaustive"][:1],
            reads=trace["reads"],candidates=len(trace["candidates"]),lookups=trace["lookups"])
    by_arm={}
    for row in reads:
        i,at,arm=row["i"],row["at"],row["arm"]
        q=qmap[i]
        by_arm[i,at,arm]=int(row["strict"])
        keys=[str(at),str(at)+"-band"+str(q["band"]),str(at)+("-low" if h[i,at]["low"] else "-other")]
        sampled=[logs[j] for j in row["probes"]]
        correct_calls=sum(v["answer"]==w for v,w in zip(sampled,"ABBA",strict=True))
        for key in keys:
            groups[key+"-"+arm].update(n=1,hit=row["hit"],answer=row["answer"],strict=row["strict"],
                copy=row["copy"],reader_error=row["hit"] and not row["answer"],
                input=sum(v["width"] for v in sampled),ties=sum(not x["answer"] for x in sampled),
                passages=len(row["ids"]),calls=4,correct_calls=correct_calls)
    last=max(x["at"] for x in reads)
    assert len(by_arm)==len(queries)*len(ARMS)*3
    buckets=[[by_arm[q["i"],last,"one"]-by_arm[q["i"],last,"rotate"]
              for q in queries if q["band"]==b] for b in range(3)]
    return dict(groups=dict(groups),routing=dict(routing),delta=paired(buckets))


def pilot_checks(queries,routes,reads,logs,stats):
    groups=stats["groups"]
    at=str(max(x["at"] for x in reads))
    n=len(queries)
    assert n==24 and groups[at+"-source"]["strict"]>=22
    assert groups[at+"-off"]["answer"]==0
    assert groups[at+"-latest"]["answer"]==0
    assert groups[at+"-group"]["copy"]==24
    sizes={}
    for b,label in enumerate(("near","middle","far")):
        c=groups[at+"-band"+str(b)+"-source"]
        assert c["n"]==8 and c["strict"]>=6
        sizes[label]=c["n"]
    for q in queries:
        r,=[z for z in reads if z["at"]==int(at) and z["i"]==q["i"] and z["arm"]=="source"]
        answers=[logs[j]["answer"] for j in r["probes"]]
        assert r["answer"]==correct(answers)
        assert not (correct(answers) and correct(answers[2:]+answers[:2]))
        assert q["stamp"] not in q["foils"]
        try:
            resolve(dict(r,ids=q["foils"],hit=False,copy=True),logs)
        except AssertionError:
            pass
        else:
            raise AssertionError("a literal hit without a source was credited")
    return dict(stories=n,foils=2*n,visible=len(routes),provided=n,empty=n,
                reopen=len(routes),index=len(routes),corrupted=n,**sizes)
