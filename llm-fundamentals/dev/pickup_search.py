"""F610. Score each arriving prefix independently of future words, options and visits."""
from __future__ import annotations

from pathlib import Path
import time

from reading_index import Library, MAX_POST, MAX_KEYS, MAX_CUE
from reading_clues import catch_up, search
from reading_collection import rescore, collection
from reading_panel import NAMES
from pickup_panel import prefix, wrong


def build(path, docs):
    start = time.monotonic()
    writes = []
    with Library(path, create=True, ignored=NAMES) as store:
        store.db.execute("PRAGMA cache_size=-2097152")
        for at in (len(docs)//4, len(docs)):
            with store.batch():
                for d in docs[store.clock:at]:
                    assert store.append(d["body"], d["label"]) == d["stamp"]
                writes.append(catch_up(store))
            print("indexed", writes[-1], round(time.monotonic()-start, 2), "s", flush=True)
        assert store.db.execute("PRAGMA quick_check").fetchall() == [("ok",)]
        assert store.db.execute("PRAGMA foreign_key_check").fetchone() is None
    return dict(bytes=Path(path).stat().st_size, seconds=time.monotonic()-start, writes=writes)


def retrieve(store, cue, label, at, *, wide, pilot):
    global_ = search(store, cue, at=at, k=16, mode="pairs")
    assert 0 <= global_["pair_reads"] <= global_["reads"] <= MAX_POST * MAX_KEYS
    assert global_["lookups"] <= MAX_CUE and global_["pair_lookups"] <= MAX_KEYS*(MAX_KEYS-1)//2
    if wide:
        extra = rescore(store, cue, global_["candidates"], at)
        assert extra["hits"][:16] == global_["hits"]
        global_["hits"] = extra["hits"][:64]
    book = collection(store, cue, label, at=at)
    result = dict(global_search=global_, book=book, recent=book["candidates"][0])
    if wide:
        result["wrong"] = collection(store, cue, wrong(label, pilot), at=at, k=1)["hits"][0]["stamp"]
    return result


def routes(path, docs, qs, pilot):
    total = len(docs)
    with Library(path, readonly=True, ignored=NAMES) as store:
        store.db.execute("PRAGMA cache_size=-2097152")
        for stage, n, at in (("early",0,total//4), ("eight",8,total),
                             ("longer",24,total), ("final",0,total)):
            for q in qs:
                cue = prefix(q["cue"], n)
                trace = retrieve(store, cue, q["label"], at, wide=stage=="final", pilot=pilot)
                assert len(trace["book"]["candidates"]) == at//(8 if pilot else 256)
                if "wrong" in trace:
                    assert docs[trace["wrong"]-1]["label"] != q["label"]
                yield dict(i=q["i"], stage=stage, at=at, cue=cue, **trace)
            print("searched", stage, at, flush=True)
