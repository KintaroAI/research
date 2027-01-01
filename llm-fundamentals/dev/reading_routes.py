"""F608. Independently index an archive, reopen it and check historical views."""
from bisect import bisect_right
from collections import defaultdict
import math
import re
import sqlite3
import time

from reading_index import Library, terms, FREQ, POST, LABEL, MAX_CUE, MAX_KEYS, MAX_POST
from reading_panel import NAMES

EXCLUDE=frozenset(w.casefold() for w in NAMES)


def plan_check(store):
    queries=((FREQ,("example",1)),(POST,("test",1,16)),(LABEL,("group",1,32)))
    plans=[str(list(store.db.execute("EXPLAIN QUERY PLAN "+s,p))) for s,p in queries]
    assert all("SEARCH" in p and "SCAN" not in p and "TEMP B-TREE" not in p for p in plans)
    return plans


def visible(store,queries,at):
    results=[]
    for q in queries:
        both=[]
        for label in (None,q["label"]):
            view=store.search(q["cue"],at=at,label=label)
            assert view["lookups"]<=MAX_CUE and len(view["keys"])<=MAX_KEYS
            assert view["reads"]<=(3 if label else MAX_KEYS*MAX_POST)
            assert all(1<=s<=at for s in view["candidates"])
            both.append(view)
        results.append(both)
    return results


def fill(path,docs,queries,at_list,alt,previous=None):
    """Write chronologically. Check after reopen, then add a future event and check again."""
    begin=time.monotonic()
    views=[]
    with Library(path,create=True,ignored=NAMES) as db:
        plans=plan_check(db)
        for at in at_list:
            with db.batch():
                for d in docs[db.clock:at]:
                    body=d["alt"] if alt and d["alt"] else d["body"]
                    assert db.append(body,d["label"])==d["stamp"]
            assert db.clock==at
            views.append(visible(db,queries,at))
        if previous is not None:
            assert views==previous
    seconds=time.monotonic()-begin
    with Library(path) as db:
        assert db.clock==len(docs)
        for r in docs:
            source=db.read(r["stamp"])
            assert source["body"]==(r["alt"] if alt and r["alt"] else r["body"])
            assert source["label"]==r["label"]
        assert [visible(db,queries,t) for t in at_list]==views
        assert db.db.execute("PRAGMA integrity_check").fetchone()==("ok",)
        postings=db.db.execute("SELECT count(*) FROM postings").fetchone()[0]
        # Historical checks include this deliberately tempting extra observation.
        # Roll it back to leave a usable immutable snapshot of the measured archive.
        db.db.execute("BEGIN IMMEDIATE")
        for q in queries:
            db.append(q["cue"],q["label"])
        assert [visible(db,queries,t) for t in at_list]==views
        db.db.rollback()
        assert db.clock==len(docs)
    return views,dict(build_seconds=seconds,postings=postings,bytes=path.stat().st_size,plans=plans,
                      sqlite=sqlite3.sqlite_version)


def alphabetical(text):
    return set(re.findall("[a-z]{5,}",text.casefold()))-EXCLUDE


class Reference:
    """Unbounded reference. No SQL, no model, no changes to deployed search."""
    def __init__(self,docs):
        self.ids=defaultdict(list)
        self.width={}
        for d in docs:
            keys=terms(d["body"],EXCLUDE)
            if d["alt"]:
                assert terms(d["alt"],EXCLUDE)==keys
            for w in keys:
                self.ids[w].append(d["stamp"])
            self.width[d["stamp"]]=len(keys)

    def query(self,text,at,allowed=None,exhaustive=False):
        words=terms(text,EXCLUDE,MAX_CUE)
        n={w:bisect_right(self.ids.get(w,()),at) for w in words}
        df={w:count for w,count in n.items() if count}
        chosen=sorted(df,key=lambda w:(df[w],w))
        if not exhaustive:
            chosen=chosen[:MAX_KEYS]
        used=defaultdict(list)
        total=0
        for w in chosen:
            stamp_list=self.ids[w]
            for i in range(df[w]-1,-1,-1):
                if allowed is None and not exhaustive and df[w]-i>MAX_POST:
                    break
                stamp=stamp_list[i]
                if allowed is None or stamp in allowed:
                    used[stamp].append(w)
                    total+=1
        entries=[]
        for stamp,matched in used.items():
            score=sum((1+math.log((at+1)/(df[w]+1)))**2 for w in matched)/math.sqrt(max(16,self.width[stamp]))
            entries.append(dict(stamp=stamp,score=score,matched=matched))
        entries.sort(key=lambda e:(e["score"],e["stamp"]),reverse=True)
        return dict(at=at,frequencies=df,lookups=len(words),keys=chosen,
                    reads=total if allowed is None else len(allowed),
                    candidates=sorted(used),hits=entries[:4])


def routes(docs,queries,views,at_list):
    ref=Reference(docs)
    for at,group in zip(at_list,views,strict=True):
        for q,(trace,hint) in zip(queries,group,strict=True):
            cue=q["cue"]
            allowed={q["stamp"],*q["foils"]}
            assert len(allowed)==3 and max(allowed)<at
            assert trace==ref.query(cue,at)
            assert hint==ref.query(cue,at,allowed)
            all_terms=ref.query(cue,at,exhaustive=True)
            earlier=docs[q["stamp"]-1]["body"]
            keys=set(terms(earlier,EXCLUDE))
            yield dict(i=q["i"],at=at,trace=trace,hint=hint,
                       exhaustive=[v["stamp"] for v in all_terms["hits"]],
                       low=not (alphabetical(earlier)&alphabetical(cue)),
                       shared=bool(keys.intersection(trace["frequencies"])),
                       selected=bool(keys.intersection(trace["keys"])))
