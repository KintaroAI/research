"""F609. Require the source, each name physically present and both option orders."""
from collections import defaultdict,Counter

from reading_scores import paired


def credit(row,logs):
    repetitions=row["records"]
    words=[logs[i]["answer"] for record in repetitions for i in record["probes"]]
    answer=words==list("ABBA")
    support=all(r["support"] for r in repetitions)
    exact=all(r["copy"] for r in repetitions)
    assert row["hit"] or not (answer or exact)
    return dict(row,answer=answer,support=support,copy=exact,
                strict=row["hit"] and support and answer)


def report(questions,routes,reads,logs):
    groups=defaultdict(Counter)
    ranking=defaultdict(Counter)
    qmap={q["i"]:q for q in questions}
    for q,r in zip(questions,routes,strict=True):
        assert q["i"]==r["i"]
        stamp=q["stamp"]
        for method,v in r["modes"].items():
            ranking[method].update(visited=stamp in v["candidates"],candidates=len(v["candidates"]),
                pairs=v["pair_reads"],reads=v["reads"],seeks=v["lookups"],extra_seeks=v["pair_lookups"])
        lists={k:[item["stamp"] for item in mode["hits"]] for k,mode in r["modes"].items()}
        lists.update(r["rank"],exhaustive=r["exhaustive"],newest=r["newest"])
        for method,ids in lists.items():
            ranking[method].update(n=1,top=stamp in ids[:1],four=stamp in ids[:4],sixteen=stamp in ids,
                low=r["low"] and stamp in ids[:1],low_n=r["low"])
    wins={}
    for r in reads:
        v=groups[r["arm"]]
        a,b=r["records"]
        tokens=[logs[i] for x in (a,b) for i in x["probes"]]
        v.update(n=1,hit=r["hit"],copy=r["copy"],answer=r["answer"],strict=r["strict"],
                 supported=r["hit"] and r["support"],unsupported=r["answer"] and not r["support"],
                 missing=2-a["support"]-b["support"],rival=a["rival"]+b["rival"],
                 same=a["text"]==b["text"],width=a["width"]+b["width"],
                 prompts=sum(t["width"] for t in tokens),ties=sum(not t["answer"] for t in tokens))
        wins[r["i"],r["arm"]]=int(r["strict"])
    delta={}
    for method,other in (("compact","newest"),("compact","lexical"),("reopen","lexical"),
                         ("raw_rank","lexical"),("reopen","raw_rank"),("oracle_note","oracle_extract")):
        by_band=[[wins[i,method]-wins[i,other] for i,q in qmap.items() if q["band"]==b] for b in range(3)]
        delta[method+"-"+other]=paired(by_band,seed=6092)
    kept=sum(wins[i,"oracle"] and wins[i,"oracle_note"] for i in qmap)
    return dict(ranking=dict(ranking),groups=dict(groups),delta=delta,kept=kept)
