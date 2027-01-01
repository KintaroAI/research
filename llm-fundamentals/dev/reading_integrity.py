"""Optional offline scan of one local notebook snapshot. No model or writes.

Check stored structure, note provenance and posting counts in index order.
We do not rebuild memberships, authenticate history or judge note content.
A consistent edit or truncation may still pass. Keep an independent backup.
"""
from __future__ import annotations

import json

from reading_book import digest_text
from reading_clues import SIZE
from reading_index import Library, MAX_TEXT, terms, _label
from reading_timeline import check_text


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _schema(db):
    tables = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    _require(("pairs" in tables)==("pair_state" in tables), "incomplete pair directory")
    required = {
        "configuration":"version ignored",
        "events":"stamp label body width",
        "postings":"term stamp frequency width",
    }
    optional = {
        "facts":"stamp ordinal passages subject field value",
        "notes":"writer stamp source content masked",
        "pair_state":"version last",
        "pairs":"term stamp frequency",
    }
    for table,columns in {**required,**optional}.items():
        if table in required or table in tables:
            info = db.execute(f"PRAGMA table_info({table})").fetchall()
            indexed = table in ("postings","pairs","notes")
            pk = [1,2] if indexed else [1]
            _require([r[1] for r in info]==columns.split() and
                     [r[5] for r in info]==pk+[0]*(len(info)-len(pk)),
                     f"missing or incompatible {table} table")
            if indexed:
                refs = db.execute(f"PRAGMA foreign_key_list({table})")
                _require([r[2:5] for r in refs]==[("events","stamp","stamp")],
                         f"missing {table} source constraint")
    for table,name,columns in (
        ("events","by_label","label stamp"),
        ("facts","by_fact","subject field stamp"),
        ("facts","by_passage_count","passages ordinal"),
        ("notes","by_source","stamp"),
        ("pairs","pair_frequency","term frequency"),
        ("postings","by_frequency","term frequency"),
    ):
        if table in tables and (table!="postings" or "pairs" in tables):
            index = db.execute("SELECT tbl_name FROM sqlite_master WHERE type='index' AND name=?",(name,))
            fields = [r[2] for r in db.execute(f"PRAGMA index_info({name})")]
            _require(index.fetchone()==(table,) and fields==columns.split(), f"missing or invalid {name} index")
    return tables


def _frequencies(db, table, expected):
    # Both WITHOUT ROWID tables are stored in (term,stamp) order. Keep one counter.
    previous = None
    seen = count = 0
    for term,frequency in db.execute(f"SELECT term,frequency FROM {table} ORDER BY term,stamp"):
        seen = seen+1 if term==previous else 1
        if not term or type(term) is not str or frequency!=seen:
            raise ValueError(f"invalid term or cumulative frequency in {table}")
        previous = term
        count += 1
    _require(count==expected, f"wrong number of rows in {table}")


def _snapshot(store):
    db = store.db
    _require(db.execute("PRAGMA quick_check").fetchone()==("ok",), "SQLite quick check failed")
    tables = _schema(db)
    _require(db.execute("PRAGMA foreign_key_check").fetchone() is None, "broken source reference")
    config = db.execute("SELECT version,ignored FROM configuration").fetchmany(2)
    _require(len(config)==1 and config[0][0]==1 and type(config[0][1]) is str
             and json.loads(config[0][1])==sorted(store.ignored),
             "invalid notebook configuration")
    passages = postings = pairs = 0
    for stamp,label,body,width in db.execute("SELECT stamp,label,body,width FROM events ORDER BY stamp"):
        passages += 1
        _require(stamp==passages, "gap in passage numbers")
        _label(label)
        _require(width==len(terms(body,store.ignored)), "wrong indexed passage width")
        postings += width
        if "pairs" in tables:
            n = min(width,SIZE)
            pairs += n*(n-1)//2
    bad = db.execute("""SELECT 1 FROM postings p JOIN events e ON p.stamp=e.stamp
                        WHERE p.width!=e.width OR p.width<1 LIMIT 1""")
    _require(bad.fetchone() is None, "wrong posting width")
    _frequencies(db,"postings",postings)
    if "pairs" in tables:
        head = db.execute("SELECT version,last FROM pair_state").fetchmany(2)
        _require(head==[(1,passages)], "pair directory out of sync")
        _frequencies(db,"pairs",pairs)

    facts = previous = 0
    if "facts" in tables:
        for stamp,ordinal,before,key,field,value in db.execute("SELECT * FROM facts ORDER BY stamp"):
            facts += 1
            _require(ordinal==facts and type(before) is int and previous<=before<=passages
                     and stamp==before+facts, "invalid fact chronology")
            previous = before
            check_text(key)
            check_text(field)
            check_text(value,MAX_TEXT)

    notes = writers = last = 0
    current = None
    if "notes" in tables:
        sql = """SELECT n.writer,n.stamp,n.source,n.content,n.masked,e.body
                 FROM notes n LEFT JOIN events e ON e.stamp=n.stamp ORDER BY n.writer,n.stamp"""
        for writer,stamp,source,natural,masked,body in db.execute(sql):
            if writer!=current:
                _require(type(writer) is str and 1<=len(writer)<=256, "invalid note writer")
                writers += 1
                current,last = writer,0
            _require(stamp==last+1, "gap in note writer prefix")
            _require(body is not None and source==digest_text(body), "note source mismatch")
            for text in (natural,masked):
                _require(type(text) is str and text.strip() and len(text)<=MAX_TEXT, "invalid note view")
            notes += 1
            last = stamp
    return dict(verified=True,at=passages+facts,passage_count=passages,fact_count=facts,
                postings=postings,pairs=pairs,paired=passages if "pairs" in tables else None,
                notes=notes,writers=writers)


def verify(store: Library) -> dict:
    """Raise ValueError or an SQLite error on failure. Preserve any caller transaction."""
    if store.db.in_transaction:
        return _snapshot(store)
    store.db.execute("BEGIN")
    try:
        return _snapshot(store)
    finally:
        store.db.rollback()


def snapshot(store: Library, destination) -> dict:
    """Save a checked SQLite snapshot under an unused name on a local filesystem.

    Publish with a no-overwrite link after verification. The fingerprint belongs
    to this copy. A SQLite backup can legitimately change file header fields.
    """
    from contextlib import closing
    from hashlib import sha256
    import os
    from pathlib import Path
    import sqlite3
    from tempfile import TemporaryDirectory

    if store.db.in_transaction:
        raise ValueError("finish the current transaction before taking a snapshot")
    path = Path(destination)
    def unused():
        for suffix in ("","-journal","-wal","-shm"):
            if os.path.lexists(str(path)+suffix):
                raise FileExistsError("choose a new filename without any existing SQLite files")
    unused()
    with TemporaryDirectory(dir=path.parent,prefix=".memory-") as stage:
        tmp = Path(stage)/"checked.db"
        tmp.touch(mode=0o600,exist_ok=False)
        with closing(sqlite3.connect(tmp)) as target:
            store.db.backup(target)
        with Library(tmp,readonly=True) as other:
            checks = verify(other)
        fingerprint = sha256()
        with tmp.open("rb") as fh:
            for buf in iter(lambda:fh.read(1<<20),b""):
                fingerprint.update(buf)
        result = dict(snapshot=str(path),sha256=fingerprint.hexdigest(),bytes=tmp.stat().st_size,
                      at=checks["at"],checks=checks)
        unused()
        os.link(tmp,path)
        return result
