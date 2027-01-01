"""Use one observation clock for text and versioned facts in the SQLite notebook.

Story retrieval, generation and document frequencies use passage ordinals.
Fact rows store both their observation number and the passage count just
before that fact. Converting between clocks takes indexed point queries.
Existing passage-only libraries need no migration or additional writes.
"""
from __future__ import annotations

from reading_index import Library, MAX_TEXT, _count
from reading_book import append, enable, resume, saved, summarize, writer_heads
from reading_clues import through


FACTS = """CREATE TABLE IF NOT EXISTS facts(
    stamp INTEGER PRIMARY KEY,
    ordinal INTEGER NOT NULL UNIQUE,
    passages INTEGER NOT NULL,
    subject TEXT NOT NULL, field TEXT NOT NULL, value TEXT NOT NULL,
    CHECK (stamp=passages+ordinal AND passages>=0 AND ordinal>0)
)"""
KEY = "CREATE INDEX IF NOT EXISTS by_fact ON facts(subject,field,stamp)"
ORDER = "CREATE INDEX IF NOT EXISTS by_passage_count ON facts(passages,ordinal)"
LATEST = """SELECT stamp,subject,field,value FROM facts
            WHERE subject=? AND field=? AND stamp<=? ORDER BY stamp DESC LIMIT 1"""


def check_text(s, limit=128):
    if type(s) is not str or not s.strip() or len(s)>limit or "\0" in s:
        raise ValueError(f"expected 1 to {limit} characters of text")
    return s


def observation(row):
    if row is not None:
        return dict(zip(("stamp","subject","field","value"),row,strict=True))
    return None


class Notebook:
    """Thin adapter for one local writer. All public numbers refer to observations."""
    def __init__(self, store: Library):
        self.store = store
        self.sql = store.db

    def _has_facts(self):
        return self.sql.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='facts'").fetchone() is not None

    @property
    def clock(self):
        if not self._has_facts():
            return self.store.clock
        # Take both maxima from the same snapshot even if an insert is in flight.
        return self.sql.execute("""SELECT COALESCE((SELECT MAX(stamp) FROM events),0)
                                   + COALESCE((SELECT MAX(ordinal) FROM facts),0)""").fetchone()[0]

    def cutoff(self, at=None):
        if at is None:
            return self.clock
        if type(at) is not int or not 0<=at<=self.clock:
            raise ValueError("time outside this archive")
        return at

    def _passages(self, at):
        if not self._has_facts():
            return at
        r = self.sql.execute("SELECT ordinal FROM facts WHERE stamp<=? ORDER BY stamp DESC LIMIT 1",(at,)).fetchone()
        return at - (r[0] if r else 0)

    def _time(self, passage):
        if not passage or not self._has_facts():
            return passage
        r = self.sql.execute("""SELECT ordinal FROM facts WHERE passages<?
                                ORDER BY passages DESC, ordinal DESC LIMIT 1""",(passage,)).fetchone()
        return passage + (r[0] if r else 0)

    def _public(self, result, at):
        """Translate only IDs. Lengths, term counts and retrieval costs must stay unchanged."""
        if not self._has_facts():
            return result
        result["at"] = at
        trace = result.get("trace",result)
        trace["at"] = at
        times = {}
        def convert(p):
            if p not in times:
                times[p] = self._time(p)
            return times[p]
        if "candidates" in trace:
            trace["candidates"] = [convert(i) for i in trace["candidates"]]
        for rows in (result.get("passages",[]),trace.get("hits",[]),
                     result.get("ranking",[]),result.get("reopened",[])):
            for row in rows:
                row["stamp"] = convert(row["stamp"])
        return result

    def _expect(self,expected):
        """Check the shared clock after reserving the write transaction."""
        if expected is not None:
            if type(expected) is not int or expected<0:
                raise ValueError("expected observation must be a nonnegative integer")
            at = self.clock
            if at!=expected:
                raise ValueError(f"expected observation #{expected}, found #{at}. Check timeline before retrying")

    def append(self, body, label="", *, if_at=None):
        with self.store.batch():
            self._expect(if_at)
            return self._time(append(self.store,body,label))

    def record(self, subject, field, value, *, if_at=None):
        """Append, including when the same value is observed twice."""
        check_text(subject)
        check_text(field)
        check_text(value,MAX_TEXT)
        with self.store.batch():
            self._expect(if_at)
            for sql in (FACTS,KEY,ORDER):
                self.sql.execute(sql)
            at = self.clock + 1
            count = self.store.clock
            self.sql.execute("INSERT INTO facts VALUES (?,?,?,?,?,?)",
                             (at,at-count,count,subject,field,value))
        return at

    def lookup(self, subject, field, *, at=None):
        at = self.cutoff(at)
        check_text(subject)
        check_text(field)
        if not self._has_facts():
            return None
        return observation(self.sql.execute(LATEST,(subject,field,at)).fetchone())

    def history(self, subject, field, *, at=None, k=8):
        """Newest first. An identical observation still counts as a new version."""
        at = self.cutoff(at)
        check_text(subject)
        check_text(field)
        _count(k)
        records = []
        if self._has_facts():
            rows = self.sql.execute("""SELECT stamp,subject,field,value FROM facts
                    WHERE subject=? AND field=? AND stamp<=? ORDER BY stamp DESC LIMIT ?""",
                    (subject,field,at,k+1))
            records = [observation(r) for r in rows]
        return dict(at=at,history=records[:k],next_at=records[k-1]["stamp"]-1 if len(records)>k else None)

    def activities(self, *, at=None):
        """List labels seen in the last 256 visible passages. No global grouping."""
        at = self.cutoff(at)
        top = self._passages(at)
        labels = {}
        low = max(0,top-256)
        for p,label in self.sql.execute("""SELECT stamp,label FROM events
                WHERE stamp>? AND stamp<=? ORDER BY stamp DESC""",(low,top)):
            if label not in labels:
                labels[label] = dict(label=label,last=self._time(p),count=0)
            labels[label]["count"] += 1
        return dict(at=at,scanned=top-low,activities=list(labels.values()),
                    next_at=self._time(low) if low else None)

    def open(self, stamp, *, at=None, note=False, writer=None):
        at = self.cutoff(at)
        if type(stamp) is not int or not 0<stamp<=at:
            raise ValueError("observation outside visible history")
        if writer is not None and not note:
            raise ValueError("--writer requires --note when opening a passage")
        if self._has_facts():
            row = self.sql.execute("SELECT stamp,subject,field,value FROM facts WHERE stamp=?",(stamp,)).fetchone()
            if row is not None:
                if note:
                    raise ValueError("a fact has no short note")
                return dict(at=at,fact=observation(row))
        p = self._passages(stamp)
        limit = self._passages(at)
        if note:
            record = saved(self.store,p,at=limit,writer=writer)
            return dict(at=at,writer=record["writer"],passages=[
                dict(stamp=stamp,label="short note",body=record["text"])])
        return dict(at=at,passages=[dict(self.store.read(p,limit),stamp=stamp)])

    def index(self):
        result = enable(self.store)
        # As with summarize, report the cutoff including any trailing facts.
        result["indexed"] = self.clock
        return result

    def recent(self, *, at=None, label=None, k=4):
        at = self.cutoff(at)
        limit = self._passages(at)
        ids = self.store.recent(k,limit,label)
        return dict(at=at,passages=[dict(self.store.read(i,limit),stamp=self._time(i)) for i in ids])

    def timeline(self, *, at=None, k=8):
        """One page of both kinds of observation, in the order they arrived."""
        _count(k)
        at = self.cutoff(at)
        before = max(0,at-k)
        rows = []
        for stamp in range(before+1,at+1):
            item = self.open(stamp,at=at)
            if "fact" in item:
                rows.append(dict(kind="fact",**item["fact"]))
            else:
                rows.append(dict(kind="passage",**item["passages"][0]))
        return dict(at=at,timeline=rows,next_at=before or None)

    def search(self, cue, *, at=None, label=None, k=4):
        at = self.cutoff(at)
        limit = self._passages(at)
        out = self.store.search(cue,k=k,at=limit,label=label)
        out["passages"] = [self.store.read(hit["stamp"],limit) for hit in out["hits"]]
        return self._public(out,at)

    def status(self, *, at=None):
        limit = self.cutoff(at)
        n = self._passages(limit)
        pair_head = through(self.store)
        writers = [dict(writer=writer,ready=last,through=self._time(last),remaining=n-last)
                   for writer,last in writer_heads(self.store,n)]
        return dict(at=limit,passage_count=n,fact_count=limit-n,writers=writers,
                    paired=None if pair_head is None else min(pair_head,n))

    def summarize(self, writer, generate, *, at=None, batch=32, limit=None, whole_batches=False):
        at = self.cutoff(at)
        out = summarize(self.store,writer,generate,at=self._passages(at),batch=batch,limit=limit,
                        whole_batches=whole_batches)
        if "through" in out:
            out["through"] = self._time(out["through"])
        return dict(out,at=at)

    def resume(self, cue, *, at=None, follow=None, **options):
        if follow is not None:
            check_text(follow)
            if options.get("names") is None:
                raise ValueError("--follow needs --names")
        at = self.cutoff(at)
        result = self._public(resume(self.store,cue,at=self._passages(at),**options),at)
        if follow is not None:
            answered = result["status"]=="answered"
            fact = self.lookup(result["answer"],follow,at=at) if answered else None
            result["follow"] = dict(field=follow, fact=fact, status=(
                "found" if fact else "missing" if answered else "skipped"))
        return result
