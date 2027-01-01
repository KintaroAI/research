"""Descriptive F610 checks from saved data. No new retrieval policy or model calls."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

from reading_audit import lines
from reading_index import terms
from reading_routes import alphabetical


def summarize(root):
    qs = {q["i"]:q for q in lines(root/"queries.jsonl")}
    routes = {(r["i"],r["stage"]):r for r in lines(root/"routes.jsonl")}
    reads = {(r["i"],r["arm"]):r for r in lines(root/"reads.jsonl") if r["stage"]=="final"}
    joins = {(r["i"],r["arm"],r["view"],r["version"]):r for r in lines(root/"joins.jsonl")}
    index,notes = [lines(root/(k+".jsonl")) for k in ("index","notes")]
    panels = json.loads((root/"panel.json").read_text())
    result = {}
    for arm in ("hint","global","wide"):
        confidence = []
        bands = [Counter() for _ in range(3)]
        # A factual lookup at a wrong story is still wrong even when the name is lucky.
        for i,q in qs.items():
            r = routes[i,"final"]
            hits = r["book" if arm=="hint" else "global_search"]["hits"]
            chosen = r[arm]["notes"][:4]
            losses = sorted(x["source"] for x in hits if x["stamp"] in chosen)
            gap = losses[1]-losses[0] if len(losses)>1 else None
            read = reads[i,arm]
            tally = Counter(stories=1,strict=read["strict"])
            for version in (0,1):
                base = next(x for x in read["rows"] if not x["flip"] and x["version"]==version)
                if base["visit"] is None:
                    tally["refused"]+=1
                    continue
                tally["accepted"] += 1
                tally["evidence"] += base["correct"]
                tally["wrong_source"] += not read["hit"]
                tally["lucky"] += not read["hit"] and base["visit"]["name"]==q["pair"][version]
                tally["accepted_both_names_visible"] += all(read["versions"][version]["present"])
            bands[q["band"]].update(tally)
            confidence.append((gap,i,tally))
        ordered = sorted((x for x in confidence if x[0] is not None), key=lambda x:x[:2])
        # An exploratory stratification of *already observed* errors. No learned cutoff.
        quarters = []
        for j in range(4):
            subset = ordered[j*len(ordered)//4:(j+1)*len(ordered)//4]
            if subset:
                quarters.append(dict(minimum=subset[0][0],maximum=subset[-1][0],
                                     counts=sum((x[-1] for x in subset),Counter())))
        result[arm] = dict(bands=bands,counts=sum(bands,Counter()),margins=quarters,
                           no_margin=len(confidence)-len(ordered))
    result["intersections"] = {}
    for method in ("budget","lex4","source","global"):
        c = Counter()
        for i,q in qs.items():
            r = routes[i,"final"]
            hit = r["hint"]["picks"]["open4"]==q["stamp"]
            also = (r["global"]["picks"]["open4"] if method=="global" else
                    r["hint"]["picks"][method])==q["stamp"]
            c["both" if hit and also else "hint_four_only" if hit else "other_only" if also else "neither"]+=1
        result["intersections"][method] = c
    def span(seq):
        return [min(seq),median(seq),max(seq)]
    result["age"] = span([panels["cutoffs"][-1]+16-q["stamp"] for q in qs.values()])
    result["words"] = span([len(q["cue"].split()) for q in qs.values()])
    result["missing"] = sum(not joins[i,"oracle","note",v]["visible"] for i in qs for v in (0,1))
    base = {x[k] for x in index for k in ("body","masked")}
    masks = {x["masked"] for x in index}
    def note_cost(ids):
        return dict(notes=len(ids),inputs=sum(notes[j]["width"] for j in ids),
                    generated=sum(len(notes[j]["ids"])+int(notes[j]["end"] is not None) for j in ids))
    result["writing"] = {key:note_cost(ids) for key,ids in
                         (("both_views",base),("rank_only",masks),("including_edits",range(len(notes))))}
    logs = lines(root/"logits_final.jsonl")
    def name_positions(arm):
        return sum(logs[k]["width"] for i in qs for case in reads[i,arm]["versions"] for k in case["probes"])
    docs = {x["stamp"]:x["body"] for x in lines(root/"docs.jsonl") if x["alt"]}
    ignored = {w.lower() for q in qs.values() for w in q["pair"]}
    support = {}
    for arm in ("hint","global","wrong","recent","stale"):
        count = Counter()
        for i,q in qs.items():
            record = reads[i,arm]
            row = next(x for x in record["rows"] if x["version"]==q["base"] and not x["flip"])
            visit = row["visit"]
            assert record["strict"]==record["copy"]
            count.update(accepted=bool(visit),supported=row["correct"],
                         wrong_source=bool(visit) and not record["hit"],
                         lucky=bool(visit) and not record["hit"] and visit["name"]==q["pair"][q["base"]])
        support[arm] = count
    result["base"] = support
    result["overlap"] = {}
    for name in ("no_long","no_index"):
        count = Counter()
        for i,q in qs.items():
            body,cue = docs[q["stamp"]],q["cue"]
            shared = (alphabetical(body)&alphabetical(cue) if name=="no_long" else
                      set(terms(body,ignored))&set(terms(cue,ignored,96)))
            if not shared:
                r = routes[i,"final"]
                count.update(n=1,hint=q["stamp"]==r["hint"]["picks"]["open4"],
                             lexical=q["stamp"]==r["hint"]["picks"]["lex"],
                             unhinted=q["stamp"]==r["global"]["picks"]["open4"])
        result["overlap"][name]=count
    result["direct"] = {}
    for arm in ("hint","oracle"):
        for view in ("source","note","augmented","cast"):
            c = Counter()
            for i in qs:
                pair = [joins[i,arm,view,v] for v in (0,1)]
                ok = all(y["strict"] for y in pair)
                body = all(joins[i,arm,"source",v]["strict"] for v in (0,1))
                c.update(retained=ok and body, lost=body and not ok, gained=ok and not body,
                         inputs=sum(logs[j]["width"] for y in pair for j in y["probes"]))
            result["direct"][arm+"/"+view] = c
    result["name_inputs"] = {key:name_positions(key) for key in ("hint","hint_all","global","wide")}
    return result


if __name__=="__main__":
    print(json.dumps(summarize(Path(sys.argv[1])),indent=2,allow_nan=False))
