"""One chronological notebook with bounded recall and optional, versioned short notes.

A note refers to a single immutable observation. Recalling a note never writes
a new observation. The same functions serve a handful of notes on a CPU and
the optional frozen reader. No model is imported until a caller asks for one.
"""
from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager, ExitStack
from hashlib import sha256
from math import isfinite
import sqlite3
import time

from reading_clues import catch_up, search, through
from reading_index import Library
from reading_collection import collection

NOTES="""CREATE TABLE IF NOT EXISTS notes(
    writer TEXT, stamp INTEGER, source TEXT NOT NULL,
    content TEXT NOT NULL, masked TEXT NOT NULL,
    PRIMARY KEY(writer,stamp), FOREIGN KEY(stamp) REFERENCES events(stamp)
) WITHOUT ROWID"""


def digest_text(text):
    return sha256(text.encode("utf-8")).hexdigest()


def append(db: Library,text: str,label=""):
    """Once the pair directory is enabled, extend it atomically with the journal."""
    if not db.db.in_transaction:
        with db.batch():
            return append(db,text,label)
    index=through(db)
    stamp=db.append(text,label)
    if index is not None:
        catch_up(db)
    return stamp


def enable(db: Library):
    state=catch_up(db)
    return dict(indexed=state["through"],added_pairs=state["pairs"])


def available(db: Library):
    return bool(db.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='notes'").fetchone())


class PendingNote(ValueError):
    """The observation is present but the requested summary is not yet available."""


def saved(db: Library,i: int,*,at=None,writer=None):
    """No fallback to an earlier writer when a particular version was requested."""
    src=db.read(i,at=at)
    if not available(db):
        raise PendingNote("no short notes yet, run summarize first")
    sql="SELECT writer,source,content,masked FROM notes WHERE stamp=?"
    if writer is None:
        data=db.db.execute(sql,(i,)).fetchmany(2)
        if len(data)>1:
            choices=" or ".join(r[0] for r in data)
            raise ValueError(f"multiple note versions, use --writer {choices}")
        row=data[0] if data else None
    else:
        row=db.db.execute(sql+" AND writer=?",(i,writer)).fetchone()
    if row is None:
        raise PendingNote("no matching note for the requested passage, run summarize first")
    if row[1]!=digest_text(src["body"]):
        raise ValueError("stored note refers to a different source")
    return dict(stamp=i,writer=row[0],source=row[1],text=row[2],masked=row[3])


def writer_heads(db: Library,at):
    """One indexed seek per writer, regardless of the number of observations."""
    if not available(db):
        return
    after=""
    while True:
        key=db.db.execute("SELECT writer FROM notes WHERE writer>? ORDER BY writer LIMIT 1",
                          (after,)).fetchone()
        if not key:
            break
        after=key[0]
        row=db.db.execute("""SELECT stamp FROM notes WHERE writer=? AND stamp<=?
                             ORDER BY stamp DESC LIMIT 1""",(after,at)).fetchone()
        if row:
            yield after,row[0]


@contextmanager
def _note_batch(db: Library):
    """Look for short gaps between appends within the connection's existing wait budget.

    Retry only the initial BEGIN IMMEDIATE on SQLITE_BUSY. The original
    timeout applies to statements and commit, which always run just once.
    """
    wait = db.db.execute("PRAGMA busy_timeout").fetchone()[0]
    deadline = time.monotonic() + wait/1000
    with ExitStack() as transaction:
        db.db.execute("PRAGMA busy_timeout=0")
        try:
            while True:
                try:
                    transaction.enter_context(db.batch())
                    break
                except sqlite3.OperationalError as exc:
                    if getattr(exc,"sqlite_errorcode",None)!=sqlite3.SQLITE_BUSY or time.monotonic()>=deadline:
                        raise
                    time.sleep(.002)
        finally:
            db.db.execute(f"PRAGMA busy_timeout={wait}")
        yield


def summarize(db: Library,writer: str,generate: Callable,*,at=None,batch=32,limit=None,whole_batches=False):
    """Generate on observations alone, outside write transactions.

    Each transaction appends a complete batch. A concurrent writer using
    the same revision causes an integrity error, never a replacement.
    """
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("choose a positive number of passages to summarize")
    if not writer or len(writer)>256 or not 1<=batch<=64:
        raise ValueError("invalid writer or batch size")
    at=db.cutoff(at)
    with _note_batch(db):
        db.db.execute(NOTES)
        db.db.execute("CREATE INDEX IF NOT EXISTS by_source ON notes(stamp)")
    row=db.db.execute("SELECT stamp FROM notes WHERE writer=? ORDER BY stamp DESC LIMIT 1",(writer,)).fetchone()
    start=min(row[0] if row else 0,at)
    stop=at if limit is None else min(at,start+limit)
    if whole_batches:
        # Keep the same prompt grouping regardless of the visible clock
        # and budget. Never fill an older group using future observations.
        if start<at and start%batch:
            raise ValueError("existing notes end in a partial batch, use ordinary summarize")
        stop -= (stop-start)%batch
    for offset in range(start+1,stop+1,batch):
        ids=range(offset,min(offset+batch,stop+1))
        records=[db.read(i,at) for i in ids]
        pairs=generate([r["body"] for r in records],db.ignored)
        with _note_batch(db):
            for item,(note,masked) in zip(records,pairs,strict=True):
                if not all(isinstance(t,str) and t.strip() and len(t)<=8192 for t in (note,masked)):
                    raise ValueError("invalid note")
                db.db.execute("INSERT INTO notes VALUES(?,?,?,?,?)",
                    (writer,item["stamp"],digest_text(item["body"]),note,masked))
    result=dict(writer=writer,at=at,added_notes=stop-start)
    if whole_batches:
        result["batch_size"]=batch
    if limit is not None or whole_batches:
        result.update(through=stop,remaining=at-stop)
    return result


def retrieve(db: Library,cue: str,*,at=None,label=None,k=16,mode="auto"):
    at=db.cutoff(at)
    if mode=="book":
        if label is None:
            raise ValueError("--mode book needs an explicit --label")
        return collection(db,cue,label,k=k,at=at)
    if label is not None or mode=="newest" or mode=="auto" and through(db) is None:
        if label is not None and mode not in ("auto","newest"):
            raise ValueError("the label filter uses its own shortlist")
        trace=db.search(cue,k=k,at=at,label=label)
        return dict(trace,mode="label" if label is not None else "newest")
    return search(db,cue,k=k,at=at,mode="pairs" if mode=="auto" else mode)


def resume(db: Library,cue: str,*,at=None,label=None,k=16,mode="auto",
           rank="lexical",read="source",reopen=0,min_gap=None,writer=None,score=None,names=None,choose=None,
           require_clear=False,pending="error"):
    """Select one source from a fragment alone. Name choices enter after selection."""
    if rank not in ("lexical","source","note") or read not in ("source","note"):
        raise ValueError("unknown ranker or view")
    if pending not in ("source","error"):
        raise ValueError("choose error or source for pending notes")
    if pending=="source" and (rank!="note" or read!="source" or writer is not None):
        raise ValueError("--pending source requires --rank note, --read source and no specific writer")
    if writer is not None and read!="note" and rank!="note":
        raise ValueError("--writer requires --rank note or --read note")
    if type(reopen) is not int or not 0<=reopen<=32 or (reopen and rank!="note"):
        raise ValueError("--reopen requires --rank note and a limit from 0 to 32")
    if min_gap is not None and (rank=="lexical" or type(min_gap) not in (int,float)
                                or not isfinite(min_gap) or min_gap<0):
        raise ValueError("--min-gap needs model ranking and a finite nonnegative threshold")
    if names is not None and (choose is None or not isinstance(names,(list,tuple)) or len(names)!=2
            or not all(isinstance(n,str) and n.isalpha() for n in names) or names[0]==names[1]):
        raise ValueError("name selection needs a reader and two distinct names")
    # A recency tiebreak is useful for browsing. It cannot resolve a
    # question. Even a one-item lexical request must compare the runner-up.
    check_tie = require_clear and rank=="lexical"
    width = 2 if check_tie and type(k) is int and k==1 else k
    trace=retrieve(db,cue,at=at,label=label,k=width,mode=mode)
    hits=trace["hits"]
    tied=check_tie and len(hits)>1 and hits[0]["score"]==hits[1]["score"]
    if width!=k:
        trace["hits"]=hits[:k]
    at=trace["at"]
    result=dict(at=at,trace=trace,rank=rank,view=read,writer=None,
                status="no-match",answer=None,passages=[])
    shortlist=[h["stamp"] for h in trace["hits"]]
    if not shortlist:
        return result
    if rank!="lexical":
        if score is None:
            raise ValueError("the requested ranking needs a reader")
        if rank=="note":
            try:
                notes=[saved(db,i,at=at,writer=writer) for i in shortlist]
            except PendingNote:
                if pending=="error":
                    raise
                # Compare the same view for every candidate. No hidden selection
                # of older passages just because newer notes have not been made.
                rank,reopen="source",0
                result.update(rank=rank,fallback="pending-notes")
        if rank=="source":
            contexts=[db.read(i,at)["body"] for i in shortlist]
        else:
            if len({r["writer"] for r in notes})!=1:
                raise ValueError("ranking needs the same note writer for all candidates")
            result["writer"]=notes[0]["writer"]
            contexts=[r["masked"] for r in notes]
        losses=score(contexts,cue,db.ignored if rank=="source" else (),db.ignored)
        if len(losses)!=len(shortlist) or not all(isfinite(x) for x in losses):
            raise ValueError("one score required per candidate")
        result["ranking"]=sorted([dict(stamp=i,nll=loss) for i,loss in zip(shortlist,losses,strict=True)],
                                 key=lambda z:z["nll"])
        selected=result["ranking"][0]["stamp"]
        if reopen:
            # Break equal source losses by the first lexical order, even if notes disagree.
            top={x["stamp"] for x in result["ranking"][:reopen]}
            subset=[p for p in shortlist if p in top]
            originals=[db.read(p,at)["body"] for p in subset]
            losses=score(originals,cue,db.ignored,db.ignored)
            if len(losses)!=len(subset) or not all(isfinite(x) for x in losses):
                raise ValueError("one finite score required per reopened passage")
            result["reopened"]=sorted([dict(stamp=p,nll=x) for p,x in zip(subset,losses,strict=True)],
                                      key=lambda r:r["nll"])
            selected=result["reopened"][0]["stamp"]
        final=result.get("reopened",result["ranking"])
        gap=final[1]["nll"]-final[0]["nll"] if len(final)>1 else None
        result["gap"]=gap
        if require_clear and gap==0:
            result.update(status="uncertain-source",reason="tie")
            return result
        if min_gap is not None and (gap is None or gap<min_gap):
            result.update(status="uncertain-source",min_gap=min_gap)
            return result
    else:
        if require_clear and not trace["hits"][0]["matched"]:
            result.update(status="uncertain-source",reason="no-overlap")
            return result
        if tied:
            result.update(status="uncertain-source",reason="tie")
            return result
        selected=shortlist[0]
    original=db.read(selected,at)
    row=original
    if read=="note":
        note=saved(db,selected,at=at,writer=result["writer"] or writer)
        row=dict(row,body=note["text"])
        result["writer"]=note["writer"]
    result.update(passages=[row],status="retrieved")
    if names is not None:
        from reading_cases import mentions
        if require_clear:
            # A draft needs an unambiguous name in both the original and the view.
            original_names=[w for w in names if mentions(original["body"],w)]
            shown_names=[w for w in names if mentions(row["body"],w)]
            if len(original_names)!=1 or shown_names!=original_names:
                result.update(status="uncertain",reason="name-evidence")
                return result
        proposals=choose(row["body"],cue,names)
        if len(proposals)!=2:
            raise ValueError("both option orders required")
        result.update(proposals=proposals,status="uncertain")
        if proposals[0]==proposals[1] and proposals[0] in names:
            result["status"]="unsupported"
            # Raw two-choice evaluation checks support after the separate answer calls.
            result["in_source"]=bool(mentions(original["body"],proposals[0]))
            rival=next(n for n in names if n!=proposals[0])
            if mentions(original["body"],rival) or mentions(row["body"],rival):
                result["other_name_present"]=rival
            if result["in_source"] and mentions(row["body"],proposals[0]):
                result.update(status="answered",answer=proposals[0])
    return result
