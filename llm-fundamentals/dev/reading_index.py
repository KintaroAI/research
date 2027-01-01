"""One append-only SQLite archive, with short term lists and causal prefix counts.

The inverted index remembers each term's cumulative document frequency
at every posting. Reading an old view therefore needs no full counts
or future statistics. There is no built-in clock other than write order.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
from pathlib import Path
import re
import sqlite3


SCHEMA = """
CREATE TABLE configuration(version INTEGER PRIMARY KEY, ignored TEXT NOT NULL);
CREATE TABLE events(
    stamp INTEGER PRIMARY KEY, label TEXT NOT NULL, body TEXT NOT NULL, width INTEGER NOT NULL
);
CREATE INDEX by_label ON events(label, stamp);
CREATE TABLE postings(
    term TEXT, stamp INTEGER, frequency INTEGER NOT NULL, width INTEGER NOT NULL,
    PRIMARY KEY(term, stamp), FOREIGN KEY(stamp) REFERENCES events(stamp)
) WITHOUT ROWID;
"""
FREQ = """SELECT frequency FROM postings WHERE term=? AND stamp<=?
          ORDER BY stamp DESC LIMIT 1"""
POST = """SELECT stamp, width FROM postings WHERE term=? AND stamp<=?
          ORDER BY stamp DESC LIMIT ?"""
LABEL = """SELECT stamp FROM events WHERE label=? AND stamp<=?
           ORDER BY stamp DESC LIMIT ?"""
SKIP = frozenset("""
the and was were for are has had have his her him with from when that this there their them
then than they into you your who what which how why she its but our out one very about
just all too only could can would should will did does not once upon time little day
said went some any where like every again now get over also until saw asked other many
""".split())
MAX_TERMS, MAX_CUE, MAX_KEYS, MAX_POST = 192, 96, 12, 16
MAX_TEXT=8192


def terms(text, ignored=(), limit=MAX_TERMS):
    if type(text) is not str or not text.strip() or len(text)>MAX_TEXT or "\0" in text:
        raise ValueError("expected 1 to 8192 characters of text")
    result={}
    for word in re.findall("[a-z]{3,}",text.casefold()):
        if word in SKIP or word in ignored or len(word)>48:
            continue
        if len(word)>4 and word.endswith("s") and not word.endswith(("ss","is","us")):
            word=word[:-1]
        result[word]=None
        if len(result)==limit:
            break
    return tuple(result)


def _label(value):
    if type(value) is not str or len(value)>128 or "\0" in value:
        raise ValueError("labels must be text, up to 128 characters")
    return value


def _count(n):
    if type(n) is not int or not 1<=n<=32:
        raise ValueError("choose between 1 and 32 passages")
    return n


def weights(clock,freq):
    return {w:(1+math.log((clock+1)/(n+1)))**2 for w,n in freq.items() if n}


def rank(matches,width,weight,k):
    scored=[(sum(weight[w] for w in keys)/math.sqrt(max(16,width[i])),i)
            for i,keys in matches.items()]
    return [dict(stamp=i,score=v,matched=matches[i]) for v,i in sorted(scored,reverse=True)[:k]]


class Library:
    """A single local writer. Every event becomes visible atomically with its postings."""

    def __init__(self,path,*,create=False,ignored=None,readonly=False):
        path=Path(path)
        if readonly and create:
            raise ValueError("cannot create read-only")
        if create:
            # Exclusive creation. Never initialize or truncate an existing database.
            with path.open("xb"):
                pass
        self.db=sqlite3.connect(path.resolve().as_uri()+("?mode=ro" if readonly else "?mode=rw"),
                                uri=True,isolation_level=None)
        self.db.execute("PRAGMA foreign_keys=ON")
        try:
            if create:
                self.db.executescript(SCHEMA)
                blocked=sorted(set(w.casefold() for w in ignored or ()))
                self.db.execute("INSERT INTO configuration VALUES(1,?)",(json.dumps(blocked),))
            row=self.db.execute("SELECT ignored FROM configuration WHERE version=1").fetchone()
            if row is None:
                raise ValueError("unsupported library version")
            self.ignored=frozenset(json.loads(row[0]))
            if ignored is not None and {w.casefold() for w in ignored}!=self.ignored:
                raise ValueError("library uses different term exclusions")
        except BaseException:
            self.db.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.db.close()

    @contextmanager
    def batch(self):
        """Group writes for throughput. Roll back together on failure."""
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield self
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    @property
    def clock(self):
        row=self.db.execute("SELECT stamp FROM events ORDER BY stamp DESC LIMIT 1").fetchone()
        return row[0] if row else 0

    def cutoff(self,at=None):
        if at is None:
            return self.clock
        if type(at) is not int or not 0<=at<=self.clock:
            raise ValueError("time outside this archive")
        return at

    def append(self,body,label=""):
        keys=terms(body,self.ignored)
        _label(label)
        if not self.db.in_transaction:
            with self.batch():
                return self._insert(body,label,keys)
        return self._insert(body,label,keys)

    def _insert(self,body,label,keys):
        stamp=self.db.execute("INSERT INTO events(label,body,width) VALUES(?,?,?)",
                              (label,body,len(keys))).lastrowid
        self.db.executemany("""INSERT INTO postings VALUES(?,?,1+coalesce((
            SELECT frequency FROM postings WHERE term=? ORDER BY stamp DESC LIMIT 1),0),?)""",
            ((w,stamp,w,len(keys)) for w in keys))
        return stamp

    def read(self,stamp,at=None):
        if type(stamp) is not int or not 0<stamp<=self.cutoff(at):
            raise ValueError("source outside visible history")
        label,body=self.db.execute("SELECT label,body FROM events WHERE stamp=?",(stamp,)).fetchone()
        return dict(stamp=stamp,label=label,body=body)

    def recent(self,k=4,at=None,label=None):
        at=self.cutoff(at)
        _count(k)
        if label is None:
            rows=self.db.execute("SELECT stamp FROM events WHERE stamp<=? ORDER BY stamp DESC LIMIT ?",(at,k))
        else:
            rows=self.db.execute(LABEL,(_label(label),at,k))
        return [i for (i,) in rows]

    def search(self,cue,*,k=4,at=None,label=None):
        """Unhinted search reads at most 96 frequencies and 192 postings.

        With an explicit label, inspect at most the last 32 records for
        that label. The cue weights still use all visible frequencies.
        """
        _count(k)
        at=self.cutoff(at)
        query=terms(cue,self.ignored,MAX_CUE)
        freq={}
        for w in query:
            row=self.db.execute(FREQ,(w,at)).fetchone()
            if row:
                freq[w]=row[0]
        selected=sorted(freq,key=lambda w:(freq[w],w))[:MAX_KEYS]
        matches,width={},{}
        reads=0
        if label is None:
            for w in selected:
                for stamp,length in self.db.execute(POST,(w,at,MAX_POST)):
                    reads+=1
                    matches.setdefault(stamp,[]).append(w)
                    width[stamp]=length
        else:
            for stamp in self.recent(k=32,at=at,label=label):
                keys=terms(self.read(stamp,at)["body"],self.ignored)
                reads+=1
                width[stamp]=len(keys)
                overlap=[w for w in selected if w in keys]
                if overlap:
                    matches[stamp]=overlap
        return dict(at=at,frequencies=freq,lookups=len(query),keys=selected,
                    reads=reads,candidates=sorted(matches),hits=rank(matches,width,weights(at,freq),k))
