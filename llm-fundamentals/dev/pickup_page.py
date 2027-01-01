"""F610. Build one offline return explorer from the verified measurements."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from reading_audit import lines


def example(root):
    docs, queries, index, notes = [lines(root/(k+".jsonl")) for k in ("docs","queries","index","notes")]
    stats = json.loads((root/"scores.json").read_text())
    panels = {(r["i"],r["stage"]):r for r in lines(root/"routes.jsonl")}
    names = {(r["i"],r["stage"],r["arm"]):r for r in lines(root/"reads.jsonl")}
    cities = {(r["i"],r["arm"],r["view"],r["version"]):r for r in lines(root/"joins.jsonl")}
    calendar = lines(root/"visits.jsonl")
    n = len(docs)
    assert n in (2048,65536)
    saved = {}
    def clock(p):
        return None if p is None else p + (16 if p<=n//4 else 32)
    def include(p,q):
        if p is None:
            return
        # The alternate is visible only on this story's exact source.
        j = p-1
        if clock(p) not in saved:
            d = docs[j]
            ctx = [[d[f], notes[index[j][f]]["text"]] for f in ("body","alt") if d[f] is not None]
            saved[clock(p)] = ctx
        if p==q["stamp"]:
            assert len(saved[clock(p)])==2
    live_file = root/"live/live.jsonl"
    if (root/"live/checked.json").is_file():
        assert live_file.read_bytes()==(root/"live-replay/live.jsonl").read_bytes()
        live = {(r["i"],r["stage"]):r["output"] for r in lines(live_file)}
        assert len(live)==4*len(queries)
    else:
        live = {}
    stories = []
    for q in queries:
        i = q["i"]
        include(q["stamp"],q)
        item = dict(i=i, base=q["base"], pair=q["pair"], label=q["label"], source=clock(q["stamp"]),
                    stages={}, direct={})
        for stage in ("early","eight","longer","final"):
            r = panels[i,stage]
            block = dict(at=clock(r["at"]), cue=r["cue"])
            for arm in ("hint","global","wide"):
                if arm not in r:
                    continue
                panel = r[arm]
                chosen = panel["picks"]["open4"]
                include(chosen,q)
                trace = r["book" if arm=="hint" else "global_search"]
                ids = [hit["stamp"] for hit in trace["hits"][:64 if arm=="wide" else 16]]
                assert set(ids)==set(panel["notes"])
                seen = q["stamp"] in trace["candidates"]
                pos = ids.index(q["stamp"])+1 if q["stamp"] in ids else 0
                rank = panel["notes"].index(q["stamp"])+1 if pos else 0
                hits = {x["stamp"]:x for x in trace["hits"]}
                final = [[clock(s),round(hits[s]["note"],4),round(hits[s]["source"],4)]
                         for s in panel["notes"][:4]]
                picked = dict(p=clock(chosen),seen=seen,num=len(trace["candidates"]),
                              pos=pos,rank=rank,top=final,slots=len(ids),
                              tokens=panel["costs"]["open4"],all=panel["costs"]["source"])
                if stage in ("early","final"):
                    outcome = names[i,stage,arm]
                    assert clock(chosen)==outcome["source"] and block["at"]==outcome["at"]
                    picked.update(rows=outcome["rows"],strict=outcome["strict"])
                block[arm] = picked
            if live:
                y = live[i,stage]
                assert y["at"]==block["at"]
                p = y["passages"][0]["stamp"]
                include(p-(16 if p<=n//4+16 else 32),q)
                assert saved[p][0][0]==y["passages"][0]["body"]
                truth = clock(q["stamp"])
                order = [z["stamp"] for z in y["ranking"]]
                losses = {h["stamp"]:h["note"] for h in r["book"]["hits"]}
                block["cli"] = dict(p=p,answer=y["answer"],fact=y.get("follow",{}).get("fact"),
                    pos=order.index(truth)+1 if truth in order else 0,
                    batch=[[clock(s),round(losses[s],6)] for s in r["hint"]["notes"][:5]],
                    live=[[z["stamp"],round(z["nll"],6)] for z in y["ranking"][:5]])
            item["stages"][stage] = block
        for arm in ("hint","oracle"):
            item["direct"][arm] = {}
            for view in ("source","note","augmented","cast"):
                result = []
                for version in (0,1):
                    r = cities[i,arm,view,version]
                    assert r["source"] == (item["source"] if arm=="oracle" else item["stages"]["final"]["hint"]["p"])
                    result.append(dict(name=r["visible"],strict=r["strict"],answers=[x["answer"] for x in r["rows"]]))
                item["direct"][arm][view] = result
        stories.append(item)
    for arm in ("hint","global","wide"):
        assert sum(x["stages"]["final"][arm]["strict"] for x in stories)==stats["groups"]["final/"+arm]["strict"]
    for arm in ("hint","oracle"):
        for view in ("source","note","augmented","cast"):
            count = sum(all(v["strict"] for v in x["direct"][arm][view]) for x in stories)
            assert count==stats["direct"][arm+"/"+view]["strict"]
    return dict(n=n,stories=stories,saved=saved,calendar=calendar,stats=stats)


def build(folder, html):
    data = example(folder)
    raw = json.dumps(data,allow_nan=False,ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
    view = Path(__file__).with_suffix(".html").read_text()
    html.parent.mkdir(parents=True,exist_ok=True)
    html.write_text(view.replace("%%DATA%%",raw),encoding="utf-8")
    print(html,len(data["stories"]),"stories",len(data["saved"]),"passages",html.stat().st_size,"bytes")


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))
