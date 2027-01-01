"""Supplement a chronological library with indexed occurrence numbers and word pairs.

Append in the same transaction as a new observation, or catch up on
recent writes explicitly. Reads never index unobserved text. The base
library remains usable without this optional, larger directory.
"""
from __future__ import annotations

from itertools import combinations
from math import sqrt

from reading_index import terms, MAX_CUE, MAX_KEYS, MAX_POST, FREQ, weights


CREATE=(
    "CREATE TABLE pair_state(version INTEGER PRIMARY KEY, last INTEGER NOT NULL)",
    "INSERT INTO pair_state VALUES(1,0)",
    "CREATE UNIQUE INDEX by_frequency ON postings(term,frequency)",
    """CREATE TABLE pairs(
            term TEXT, stamp INTEGER, frequency INTEGER NOT NULL,
            PRIMARY KEY(term,stamp), FOREIGN KEY(stamp) REFERENCES events(stamp)
        ) WITHOUT ROWID""",
    "CREATE UNIQUE INDEX pair_frequency ON pairs(term,frequency)",
)
INSERT="""INSERT INTO pairs VALUES(?,?,1+coalesce((
    SELECT frequency FROM pairs WHERE term=? ORDER BY stamp DESC LIMIT 1),0))"""
PAIR_FREQ=FREQ.replace("postings","pairs")
SINGLE_SEEK="SELECT stamp FROM postings WHERE term=? AND frequency=?"
PAIR_SEEK=SINGLE_SEEK.replace("postings","pairs")
SIZE=24
MODES=("rescore","spaced","pairs_recent","pairs")


def pair_keys(keys):
    # Terms already exclude punctuation. The space is unambiguous.
    return (a+" "+b for a,b in combinations(sorted(keys),2))


def through(store):
    if not store.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='pair_state'").fetchone():
        return None
    row=store.db.execute("SELECT last FROM pair_state WHERE version=1").fetchone()
    if not row:
        raise ValueError("unknown pair directory version")
    return row[0]


def catch_up(store):
    """One transactional rebuild at first use, then incremental catch-up."""
    if not store.db.in_transaction:
        with store.batch():
            return catch_up(store)
    previous=through(store)
    if previous is None:
        for sql in CREATE:
            store.db.execute(sql)
        previous=0
    last=store.clock
    if previous>last:
        raise ValueError("index is newer than the archive")
    count=0
    for i in range(previous+1,last+1):
        body=store.read(i,at=last)["body"]
        keys=terms(body,store.ignored)[-SIZE:]
        store.db.executemany(INSERT,((k,i,k) for k in pair_keys(keys)))
        count+=len(keys)*(len(keys)-1)//2
    store.db.execute("UPDATE pair_state SET last=? WHERE version=1",(last,))
    return dict(previous=previous,through=last,pairs=count)


def samples(n,m,spaced):
    """Distinct one-based ranks in ascending order. No walk through older postings."""
    if not 0<=m<=n:
        raise ValueError("sample exceeds list size")
    if spaced:
        return [1+((2*i+1)*n)//(2*m) for i in range(m)]
    return list(range(n-m+1,n+1))


def counts(db,sql,keys,at):
    result={}
    for key in keys:
        record=db.execute(sql,(key,at)).fetchone()
        if record:
            result[key]=record[0]
    return result


def schedule(freq,combos,mix):
    singles=sorted(freq,key=lambda w:(freq[w],w))[:MAX_KEYS]
    budget=sum(min(MAX_POST,freq[w]) for w in singles)
    remaining=budget
    calls=[]
    for paired,source,ordered in (
        (True,combos,sorted(combos,key=lambda w:(combos[w],w))),
        (False,freq,singles),
    ):
        limit=budget//2 if paired and mix else 0 if paired else remaining
        for key in ordered:
            m=min(MAX_POST,source[key],limit)
            if not m:
                break
            calls.append((paired,key,source[key],m))
            limit-=m
            remaining-=m
    assert remaining==0
    return calls,budget


def search(store,cue,*,mode="pairs",at=None,k=16):
    if mode not in MODES or type(k) is not int or not 1<=k<=32:
        raise ValueError("invalid search mode or shortlist size")
    at=store.cutoff(at)
    if (through(store) or 0)<at:
        raise ValueError("build or update the pair index before searching")
    query=terms(cue,store.ignored,MAX_CUE)
    freq=counts(store.db,FREQ,query,at)
    mix=mode.startswith("pairs")
    spaced=mode in ("spaced","pairs")
    singles=sorted(freq,key=lambda w:(freq[w],w))[:MAX_KEYS]
    pairs=list(pair_keys(singles)) if mix else []
    combos=counts(store.db,PAIR_FREQ,pairs,at)
    plan,budget=schedule(freq,combos,mix)
    candidates=set()
    pair_reads=0
    for paired,term,n,m in plan:
        sql=PAIR_SEEK if paired else SINGLE_SEEK
        for rank in samples(n,m,spaced):
            stamp,=store.db.execute(sql,(term,rank)).fetchone()
            if not 1<=stamp<=at:
                raise ValueError("future posting")
            candidates.add(stamp)
        if paired:
            pair_reads+=m
    weight=weights(at,freq)
    hits=[]
    for stamp in sorted(candidates):
        keys=terms(store.read(stamp,at)["body"],store.ignored)
        shared=sorted(weight.keys()&set(keys),key=lambda w:(freq[w],w))
        score=sum(weight[w] for w in shared)/sqrt(max(16,len(keys)))
        hits.append(dict(stamp=stamp,matched=shared,score=score))
    hits.sort(key=lambda r:(r["score"],r["stamp"]),reverse=True)
    return dict(at=at,mode=mode,lookups=len(query),pair_lookups=len(pairs),reads=budget,
                pair_reads=pair_reads,candidates=sorted(candidates),hits=hits[:k])
