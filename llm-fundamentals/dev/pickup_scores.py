"""F610. Pair evidence with predictions. Use stories, never individual probes, as replicates."""
from collections import Counter, defaultdict
import random


def intervals(qs, measures):
    # Within each story retain both edits, every ablation and the assigned book.
    groups = [[q["i"] for q in qs if q["band"] == b] for b in range(3)]
    rng = random.Random(6102)
    values = {k:[] for k in measures}
    def calc(ids, data):
        denominator = sum(data[i][1] for i in ids)
        return sum(data[i][0] for i in ids)/denominator if denominator else None
    for _ in range(5000):
        ids = [i for group in groups for i in rng.choices(group,k=len(group))]
        for key,data in measures.items():
            value = calc(ids, data)
            if value is not None:
                values[key].append(value)
    output = {}
    for key, sample in values.items():
        sample.sort()
        bounds = [sample[124],sample[4875]] if len(sample)==5000 else [None,None]
        output[key] = [calc([q["i"] for q in qs], measures[key]), *bounds]
    return output


def aggregate(qs, routes, reads, joins):
    qmap = {q["i"]:q for q in qs}
    groups, direct = defaultdict(Counter), defaultdict(Counter)
    ranks, changes = defaultdict(Counter), defaultdict(Counter)
    endpoints = {}
    probes = defaultdict(list)
    selected = {}
    measures = defaultdict(dict)
    for r in reads:
        v = groups[r["stage"]+"/"+r["arm"]]
        v.update(n=1, hit=r["hit"], names=r["individual"], accepted=r["accepted"], cities=r["cities"],
                 strict=r["strict"], literal=r["copy"], answer=r["answer"])
        endpoints[r["i"],r["stage"],r["arm"]] = r["strict"]
    for r in joins:
        probes[r["i"],r["arm"],r["view"]].append(r)
    for (i,arm,view), pair in probes.items():
        assert [r["version"] for r in pair] == [0,1]
        strict = all(r["strict"] for r in pair)
        direct[arm+"/"+view].update(n=1, strict=strict, literal=all(r["literal"] for r in pair),
            answer=all(r["answer"] for r in pair), visible=all(r["visible"] for r in pair),
            individual=sum(r["individual"] for r in pair))
        endpoints[i,arm,view] = strict
    for row in routes:
        i, stage = row["i"], row["stage"]
        stamp = qmap[i]["stamp"]
        for arm in ("global","hint","wide"):
            if arm not in row:
                continue
            route = row[arm]
            trace = row["book" if arm=="hint" else "global_search"]
            ids = [h["stamp"] for h in trace["hits"][:64 if arm=="wide" else 16]]
            v = ranks[stage+"/"+arm]
            v.update(n=1, reached=stamp in trace["candidates"], candidates=len(trace["candidates"]),
                     reads=trace["reads"], matched=stamp in ids, slots=len(ids),
                     note4=stamp in route["notes"][:4], prefix=route["count"])
            source = route["picks"]["source"] == stamp
            pick = route["picks"]["open4"]
            selected[i,stage,arm] = pick
            for method,key in route["picks"].items():
                v.update({method:int(key == stamp), "tokens_"+method:route["costs"][method]})
            v.update(retained=source and pick==stamp, lost=source and pick!=stamp,
                     gained=not source and pick==stamp)
            if stage == "final" and arm == "hint":
                measures["retained"][i] = (int(source and pick==stamp),int(source))
                for method in ("source","lex4","budget"):
                    measures["source_vs_"+method][i] = (int(pick==stamp)-int(route["picks"][method]==stamp),1)
                measures["positions"][i] = (route["costs"]["open4"],route["costs"]["source"])
    for i,q in qmap.items():
        for arm in ("global","hint"):
            for a,b in (("eight","longer"),("longer","final"),("eight","final"),("early","final")):
                x,y = selected[i,a,arm],selected[i,b,arm]
                changes[arm+"/"+a+"/"+b].update(n=1,changed=x!=y,fix=x!=q["stamp"]==y,
                    regression=x==q["stamp"]!=y,both=x==q["stamp"]==y)
        a = endpoints[i,"final","hint"]
        b = endpoints[i,"final","global"]
        measures["primary"][i] = (int(a)-int(b),1)
        x,y = endpoints[i,"oracle","source"],endpoints[i,"oracle","note"]
        measures["direct"][i] = (int(x and y),int(x))
    ci = intervals(qs,measures)
    return dict(groups=groups,direct=direct,ranking=ranks,changes=changes,intervals=ci)
