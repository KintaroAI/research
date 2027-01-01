"""Export a live, appendable notebook and replay measured choices with saved predictions on CPU.

Only the base spelling and base calendar are published into the notebook.
The paired interventions and incoming test fragments stay in the evaluation log.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import shutil
import tempfile
import time

from memory_fetch import digest
from reading_assist import Assistant
from reading_audit import lines
from reading_cases import prompt, fingerprint
from reading_clues import catch_up
from reading_index import Library
from reading_panel import NAMES
from reading_timeline import Notebook


def publish(dbpath, docs, visits, notes, index):
    """Replay each actual observation. Use batched commits for contiguous runs of text."""
    begin = time.monotonic()
    with Library(dbpath, create=True, ignored=NAMES) as db:
        db.db.execute("PRAGMA cache_size=-2097152")
        book = Notebook(db)
        for start,stop in ((0,len(docs)//4),(len(docs)//4,len(docs))):
            for record in visits[:16] if not start else visits[16:]:
                assert book.record(record["name"],"city",record["city"]) == record["time"]
            with db.batch():
                for doc in docs[start:stop]:
                    assert db.append(doc["body"],doc["label"])==doc["stamp"]
                size = catch_up(db)
            print("replayed",size,round(time.monotonic()-begin,1),"s",flush=True)
        pos = 0
        def saved(texts,ignored):
            nonlocal pos
            for text in texts:
                assert text == docs[pos]["body"]
                ids = index[pos]
                assert fingerprint(text) == notes[ids["body"]]["source"]
                pos += 1
                yield tuple(notes[ids[key]]["text"] for key in ("body","masked"))
        writer = Assistant(".").writer
        status = book.summarize(writer,saved,batch=64)
        assert status["added_notes"] == pos == len(docs)
        assert book.clock==len(docs)+len(visits)
        assert db.db.execute("PRAGMA quick_check").fetchall()==[("ok",)]
        print("stored",status,round(time.monotonic()-begin,1),"s",flush=True)


def check(path,root,docs,qs,visits,index,notes):
    """Use the live search and time conversions. Substitute only the measured neural calls."""
    name_rows = {(x["i"],x["stage"]):x for x in lines(root/"reads.jsonl") if x["arm"]=="hint"}
    answers = {stage:lines(root/("logits_"+stage+".jsonl")) for stage in ("early","final")}
    tally = Counter()
    with Library(path,readonly=True) as db:
        db.db.execute("PRAGMA cache_size=-2097152")
        book = Notebook(db)
        assert book.clock==len(docs)+32
        for r in visits:
            f = book.open(r["time"])["fact"]
            assert f==dict(stamp=r["time"],subject=r["name"],field="city",value=r["city"])
        for row in lines(root/"routes.jsonl"):
            stage, i, here = row["stage"],row["i"],row["at"]
            at = here + (16 if stage=="early" else 32)
            q = qs[i]
            def order(s):
                return s + (16 if s<=len(docs)//4 else 32)
            candidates = row["book"]["hits"]
            top = row["hint"]["notes"][:4]
            calls = []
            def score(texts,cue,mask,ignore):
                assert ignore==db.ignored and cue==row["cue"]
                kind = "source" if calls else "note"
                assert bool(mask) == bool(calls)
                hits = [x for x in candidates if not calls or x["stamp"] in top]
                calls.append(kind)
                for text,x in zip(texts,hits,strict=True):
                    j = x["stamp"]-1
                    expected = docs[j]["body"] if kind=="source" else notes[index[j]["masked"]]["text"]
                    assert text==expected
                return [x[kind] for x in hits]
            def choose(text,cue,names):
                y = name_rows[i,stage]["versions"][q["base"]]
                proposals = []
                for probe,opts in zip(y["probes"],(names,names[::-1]),strict=True):
                    log = answers[stage][probe]
                    assert log["sha"]==fingerprint(prompt([text],cue,opts))
                    proposals.append(dict(zip("AB",opts)).get(log["answer"]))
                return proposals
            extra = dict(names=q["pair"],choose=choose,follow="city") if stage in answers else {}
            result = book.resume(row["cue"],at=at,mode="book",label=q["label"],rank="note",
                                 reopen=4,score=score,**extra)
            assert calls==["note","source"]
            assert [x["stamp"] for x in result["trace"]["hits"]]==[order(x["stamp"]) for x in candidates]
            assert result["trace"]["candidates"]==[order(s) for s in row["book"]["candidates"]]
            assert result["at"]==result["trace"]["at"]==at
            assert [z["stamp"] for z in result["ranking"]]==[order(s) for s in row["hint"]["notes"]]
            assert set(z["stamp"] for z in result["reopened"])==set(map(order,top))
            assert result["passages"][0]["stamp"]==order(row["hint"]["picks"]["open4"])
            tally["searches"] += 1
            if extra:
                record = name_rows[i,stage]
                expected = next(z for z in record["rows"] if z["version"]==q["base"] and not z["flip"])
                assert record["source"]==result["passages"][0]["stamp"]
                assert result["proposals"]==expected["proposals"]
                visit = expected["visit"]
                if visit is None:
                    assert result["answer"] is None and result["follow"]["status"]=="skipped"
                else:
                    assert result["answer"]==visit["name"]
                    assert result["follow"]["fact"]==dict(stamp=visit["time"],subject=visit["name"],
                                                          field="city",value=visit["city"])
                tally["decisions"] += 1
    assert tally==dict(searches=4*len(qs),decisions=2*len(qs))
    print("Notebook decisions agree with the saved calls",dict(tally),flush=True)


def export(root, output):
    if not __debug__:
        raise RuntimeError("enable assertions for notebook export")
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory() as work:
        dbpath = Path(work)/"live.db"
        docs, visits, notes, index = (lines(root/(name+".jsonl")) for name in ("docs","visits","notes","index"))
        qs = {q["i"]:q for q in lines(root/"queries.jsonl")}
        publish(dbpath,docs,visits,notes,index)
        check(dbpath,root,docs,qs,visits,index,notes)
        with dbpath.open("rb") as src, output.open("xb") as dest:
            shutil.copyfileobj(src,dest,length=8<<20)
        checksum = digest(dbpath)
        assert digest(output)==checksum
        print("SHA256",checksum,output,"bytes",output.stat().st_size,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    export(args.root,args.output)
