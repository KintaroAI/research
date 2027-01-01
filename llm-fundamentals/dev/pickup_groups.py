"""Verify saved note text across irregular backfill cutoffs on a disposable copy."""
from collections import Counter
from itertools import cycle
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

from memory_fetch import digest
from pickup_writer import Stream, BATCH, remaining, write
from reading_index import Library
from reading_integrity import verify


def compare(old, new, n, output):
    """Check each note and its raw observation. Preserve all differences."""
    counts = Counter()
    with Library(old,readonly=True) as src, Library(new,readonly=True) as dst:
        assert verify(src)==verify(dst)
        for table in ("events","facts"):
            sql = f"SELECT * FROM {table} ORDER BY stamp"
            for a,b in zip(src.db.execute(sql),dst.db.execute(sql),strict=True):
                assert a==b
                counts[table] += 1
        sql = "SELECT writer,stamp,source,content,masked FROM notes ORDER BY writer,stamp"
        with (output/"changes.jsonl").open("x") as log:
            for a,b in zip(src.db.execute(sql),dst.db.execute(sql),strict=True):
                assert a[:3]==b[:3]
                counts.update(notes=1,natural_changes=a[3]!=b[3],masked_changes=a[4]!=b[4])
                if a!=b:
                    print(json.dumps(dict(stamp=a[1],saved=a[3:],new=b[3:])),file=log)
    assert counts["notes"]==counts["events"]==n and counts["facts"]==32
    return counts


def schedule(s,n,first):
    """Allow both data starvation and insufficient spare time with a known end."""
    def clock(i):
        return i+16+16*(i>first) if i else 0

    growth = cycle([17,55,123,61,171,87])
    budgets = cycle([24,66,143,31,177,139])
    cuts = []
    current = 0
    while current<n:
        current = min(n,current+next(growth))
        cuts.append(current)
    cuts = sorted(set(cuts+[first,first+1]))
    done = deferred = 0
    log = []
    for step,count in enumerate(cuts):
        at = clock(count)
        cap = next(budgets)
        result = s("summarize","--whole-batches","--limit",cap,"--at",at)
        expected = min(count-done,cap)//BATCH*BATCH
        assert result["at"]==at and result["batch_size"]==BATCH and result["added_notes"]==expected
        done += expected
        assert done<=count and result["through"]==clock(done) and result["remaining"]==count-done
        if not expected and done<count:
            deferred += 1
        state = s("status","--at",at)
        assert state["passage_count"]==count and state["fact_count"]==at-count
        if done:
            w, = state["writers"]
            assert w["ready"]==done and w["remaining"]==count-done and w["through"]==clock(done)
        else:
            assert not state["writers"]
        log.append(dict(at=at,budget=cap,added=expected,visible=count,ready=done))
        if step==len(cuts)//2:
            s.close()
            assert state==s("status","--at",at)
        if step%10==0:
            print("through",done,"visible",count,"of",n,flush=True)
    last = s("summarize","--whole-batches")
    assert last["added_notes"]==n-done and last["remaining"]==0 and last["through"]==n+32
    assert s("summarize","--whole-batches","--limit",33)["added_notes"]==0
    assert deferred and s.starts==2
    return log,deferred


def run(root,model,output,n,first):
    start = time.monotonic()
    original = root/"writer/incremental.db"
    with tempfile.TemporaryDirectory() as folder:
        reference = Path(folder)/"reference.db"
        local = Path(folder)/"working.db"
        shutil.copyfile(original,reference)
        pin = digest(original)
        assert digest(reference)==pin
        shutil.copyfile(reference,local)
        # Drop only the generated note rows of our private temporary copy.
        with Library(local) as book:
            assert book.clock==n
            with book.batch():
                assert book.db.execute("DELETE FROM notes").rowcount==n
        with (output/"commands.jsonl").open("x") as log:
            s = Stream(local,model,log)
            try:
                calls,held = schedule(s,n,first)
            finally:
                s.close()
        write(output,"schedule",calls)
        counts = compare(reference,local,n,output)
        assert digest(original)==digest(reference)==pin
    result = dict(checks=counts,original=pin,calls=len(calls),deferred=held,starts=s.starts,
                  seconds=time.monotonic()-start)
    write(output,"checked",result)
    print(result,flush=True)
    if counts["natural_changes"] or counts["masked_changes"]:
        raise ValueError("note text differs, see changes.jsonl")


def main(split,out,model):
    if not __debug__ or split not in ("pilot","run"):
        raise ValueError("use assertions and a valid split")
    root = Path(out)/split
    stats = json.loads((root/"writer/checked.json").read_text())
    n = stats["checks"]["notes"]
    if split=="run":
        pilot = json.loads((root.parent/"pilot/groups/checked.json").read_text())
        assert pilot["checks"]["notes"]==2048
        assert not (pilot["checks"]["natural_changes"] or pilot["checks"]["masked_changes"])
        estimate = pilot["seconds"]*n/2048*1.25+600
        print("Forecast",estimate,"seconds",flush=True)
        if remaining()<estimate:
            raise RuntimeError("not enough time for the main group check")
    assert n%BATCH==0 and n>stats["goal"]//4
    output = root/"groups"
    output.mkdir()
    run(root,model,output,n,stats["goal"]//4)


if __name__=="__main__":
    main(*sys.argv[1:])
