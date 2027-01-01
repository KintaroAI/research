"""F609. One address decision per cue, independent of both name options."""
import time

from reading_index import Library
from reading_clues import catch_up,search,MODES,PAIR_FREQ,PAIR_SEEK,SINGLE_SEEK
from reading_panel import NAMES
from reading_routes import Reference


def build(path,docs):
    t=time.monotonic()
    size=len(docs)
    markers=[size//4,size//2,size]
    with Library(path,create=True,ignored=NAMES) as db:
        db.db.execute("PRAGMA cache_size=-524288")
        written=[]
        for m in markers:
            with db.batch():
                for doc in docs[db.clock:m]:
                    assert db.append(doc["body"],doc["label"])==doc["stamp"]
                written.append(catch_up(db))
            print("indexed",m,"passages",written[-1],round(time.monotonic()-t,1),"s",flush=True)
        plans=[]
        for sql in (PAIR_FREQ,PAIR_SEEK,SINGLE_SEEK):
            text=str(list(db.db.execute("EXPLAIN QUERY PLAN "+sql,("test",1))))
            assert "SEARCH" in text and "SCAN" not in text and "TEMP B-TREE" not in text
            plans.append(text)
        assert db.db.execute("PRAGMA integrity_check").fetchone()==("ok",)
    return dict(bytes=path.stat().st_size,seconds=time.monotonic()-t,plans=plans,writes=written)


def routes(path,docs,queries,prior):
    ref=Reference(docs)
    with Library(path,readonly=True) as db:
        for q,r in zip(queries,prior,strict=True):
            assert q["i"]==r["i"] and r["at"]==len(docs)
            text=q["cue"]
            prior_view=db.search(text)
            assert prior_view==r["trace"]
            modes={mode:search(db,text,mode=mode) for mode in MODES}
            assert all(x["reads"]==prior_view["reads"] for x in modes.values())
            assert modes["rescore"]["candidates"]==prior_view["candidates"]
            rank=ref.query(text,len(docs),exhaustive=True)
            assert [x["stamp"] for x in rank["hits"]]==r["exhaustive"]
            # Score all visible matches for a separate unlimited reference.
            from reading_index import weights,rank as order
            freq=rank["frequencies"]
            postings={}
            for w in rank["keys"]:
                for i in ref.ids[w]:
                    postings.setdefault(i,[]).append(w)
            exhaustive=order(postings,ref.width,weights(len(docs),freq),16)
            yield dict(i=q["i"],modes=modes,low=r["low"],
                       newest=[h["stamp"] for h in prior_view["hits"]],
                       exhaustive=[v["stamp"] for v in exhaustive])


def winners(row,values):
    """Negative log-likelihood is minimized. Keep earlier positions on exact ties."""
    ids=[v["stamp"] for v in row["modes"]["pairs"]["hits"]]
    if not ids:
        return dict.fromkeys(("source","extract","note","rotate"),[])
    result={}
    for arm in ("source","note","extract","rotate"):
        scores=[v["loss"]["note" if arm=="rotate" else arm] for v in values]
        assert [v["stamp"] for v in values]==ids
        if arm=="rotate":
            scores=scores[1:]+scores[:1]
        result[arm]=[ids[i] for i in sorted(range(len(ids)),key=lambda i:scores[i])]
    return result


def policies(q,row):
    def first(ids):
        return ids[:1]
    source=[q["stamp"]]
    mixed=first([v["stamp"] for v in row["modes"]["pairs"]["hits"]])
    chosen=row["rank"]
    return dict(newest=(first(row["newest"]),"source"),lexical=(mixed,"source"),
                raw_rank=(first(chosen["source"]),"source"),
                extract_rank=(first(chosen["extract"]),"source"),
                rotated=(first(chosen["rotate"]),"source"),
                reopen=(first(chosen["note"]),"source"),
                extract=(first(chosen["note"]),"extract"),
                compact=(first(chosen["note"]),"note"),
                oracle=(source,"source"),oracle_note=(source,"note"),
                oracle_extract=(source,"extract"),off=([],"source"))
