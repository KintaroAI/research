"""F645 exploratory checks for reused links across otherwise distinct questions."""
from collections import Counter
from pathlib import Path
import sys

from .audit import load, log, require, save
from .expand_gate import PIN, sources
from .model import digest
from .campaign import verify


def summarize(items):
    groups = Counter(tuple(v["titles"]) for v in items)
    edges = Counter(tuple(v["titles"][-2:]) for v in items)
    return dict(rows=len(items),paths=len(groups),links=len(edges),
                repeated=sum(1 for n in edges.values() if n>1),
                duplicate_victim=sum(v["same"] for v in items),
                examples=items)


def run(vectors,flat,root,links,out,spec):
    raw = sources(vectors,flat,root,links)
    require(verify(out,spec)["reference"]==PIN,"prior")
    scores,ranks = out/"scores.jsonl",out/"ranks.jsonl"
    summary = load(out/"summary.json")
    require(digest(scores)==summary["scores_sha256"] and digest(ranks)==summary["ranks_sha256"],
            "frozen results")
    events = {"lost":[],"gained":[],"chain":[]}
    for item,r,s in zip(log(raw),log(ranks),log(scores),strict=True):
        require(item["id"]==r["case"]==s["case"],"record order")
        if len(s["gold"])<3:
            continue
        good = set(s["gold"])
        link,follow = (good<=set(r["ranking"][k]) for k in ("Link","Follow"))
        if link==follow and not s["flags"]["chain"]:
            continue
        labels = [p["title"] for p in item["paragraphs"]]
        def title(i):
            return labels[i-1] if i else None
        a,b,c = r["order"][0],r["Follow"]["source"],r["Follow"]["pick"]
        path = [title(i) for i in (a,b,c)]
        row = dict(case=r["case"],titles=path,replaced=title(r["victim"]),
                   same=title(r["victim"])==title(b))
        if link!=follow:
            events["gained" if follow else "lost"].append(row)
        if s["flags"]["chain"]:
            require([a,b] in s["links"] and [b,c] in s["links"],"path")
            events["chain"].append(row)
    totals = summary["groups"]["primary"]["paired"]["Follow"]["Link"]
    require(all(len(events[k])==totals[k] for k in ("lost","gained")) and
            len(events["chain"])==summary["decision"]["gains_with_chain"],"coverage")
    result = {k:summarize(v) for k,v in events.items()}
    save(out/"repeated.json",result)
    print({k:{name:q for name,q in v.items() if name!="examples"} for k,v in result.items()})


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
