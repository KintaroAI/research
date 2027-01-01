"""F610 CPU diagnostic for the exported notebook, measured calls and unbatched requests.

Counts the stored spelling and schedule only. Reconstruct token IDs from
live text with the pinned tokenizer. Live GPU tensors were not recorded.
Differences in inputs or ranks need not cause a change in the winner.
"""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
import sys

from tokenizers import Tokenizer

from memory_fetch import FILES, digest
from reading_audit import NAMES, lines
from reading_note_audit import encode, masked, sha


def stored(root, tok):
    """Compare both saved views with the writer's original output tokens."""
    notes = lines(root/"notes.jsonl")
    index = lines(root/"index.jsonl")
    counts = Counter()
    records = {}
    uri = (root/"notebook.db").resolve().as_uri()+"?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri,uri=True)) as db:
        assert set(json.loads(db.execute("SELECT ignored FROM configuration").fetchone()[0]))==NAMES
        texts = db.execute("SELECT stamp,body FROM events ORDER BY stamp")
        views = db.execute("SELECT stamp,source,content,masked FROM notes ORDER BY writer,stamp")
        for (i,text),(j,source,raw,anon),r in zip(texts,views,index,strict=True):
            assert i==j==r["stamp"] and sha(text)==source
            for key,view in (("body",raw),("masked",anon)):
                old = notes[r[key]]
                assert old["text"]==view
                counts[key+"_changed"] += encode(tok,view)!=old["ids"]
            records[i] = (text,anon,notes[r["masked"]]["ids"])
    counts["passages"] = len(records)
    return records,counts


def boundary(rank, truth):
    """Rank is one-based. The loss gap is from the last reopened note to the next."""
    order = sorted(rank,key=rank.get)
    return dict(truth_rank=order.index(truth)+1 if truth in rank else None,
                gap=rank[order[4]]-rank[order[3]])


def check(root, model):
    if not __debug__:
        raise ValueError("enable assertions")
    tokenizer = model/"tokenizer.json"
    assert digest(tokenizer)==FILES["tokenizer.json"]
    tok = Tokenizer.from_file(str(tokenizer))
    docs,storage = stored(root,tok)
    queries = {r["i"]:r for r in lines(root/"queries.jsonl")}
    visits = lines(root/"visits.jsonl")
    routes = {(r["i"],r["stage"]):r for r in lines(root/"routes.jsonl")}
    requests = lines(root/"live/live.jsonl")
    original = json.loads((root/"live/checked.json").read_text())["counts"]
    split = len(docs)//4
    def clock(i):
        return i+16+16*(i>split)
    report = dict(stored=storage,stages={},changed_sources=[])
    for stage,reference in original.items():
        calls = lines(root/f"losses_{stage}.jsonl")
        c = report["stages"][stage] = Counter(changed_same_four=0,changed_other_four=0,
            changed_with_note_input_change=0,changed_both_in_intersection=0)
        seen = set()
        for row in requests:
            if row["stage"]!=stage:
                continue
            i,y = row["i"],row["output"]
            assert i not in seen
            seen.add(i)
            q,r = queries[i],routes[i,stage]
            assert row["command"][1]==r["cue"] and y["at"]==clock(r["at"])
            suffix = encode(tok,masked(r["cue"]))
            assert suffix==r["suffix"]
            hits = {clock(h["stamp"]):h for h in r["book"]["hits"]}
            assert list(hits)==[x["stamp"] for x in y["trace"]["hits"]]
            assert len(hits)==len(y["ranking"])==16 and len(y["reopened"])==4
            assert hits.keys()=={x["stamp"] for x in y["ranking"]}
            changed_ids = 0
            for key,kind in (("ranking","note"),("reopened","source")):
                for item in y[key]:
                    h = hits[item["stamp"]]
                    text,anon,ids = docs[h["stamp"]]
                    call = calls[h[kind+"_id"]]
                    assert call["suffix"]==suffix
                    assert call["context"]==(ids if kind=="note" else encode(tok,masked(text)))
                    if kind=="note":
                        changed_ids += encode(tok,anon)!=ids
                    c[kind+"_pairs"] += 1
            before = set(map(clock,r["hint"]["notes"][:4]))
            after = {a["stamp"] for a in y["reopened"]}
            assert after=={a["stamp"] for a in y["ranking"][:4]}
            truth = clock(q["stamp"])
            old,new = clock(r["hint"]["picks"]["open4"]),y["passages"][0]["stamp"]
            assert old in before and new in after and new==y["reopened"][0]["stamp"]
            c.update(requests=1,note_input_changes=changed_ids,requests_with_changes=bool(changed_ids),
                     same_four=before==after,same_source=old==new,batch_hit=old==truth,live_hit=new==truth,
                     gains=new==truth and old!=truth,losses=old==truth and new!=truth)
            if old!=new:
                c["changed_same_four" if before==after else "changed_other_four"] += 1
                c["changed_both_in_intersection"] += {old,new}<=before&after
                c["changed_with_note_input_change"] += bool(changed_ids)
                report["changed_sources"].append(dict(i=i,stage=stage,truth=truth,batch=old,live=new,
                    same_four=before==after,old_still_open=old in after,new_was_open=new in before,
                    batch_notes=boundary({s:h["note"] for s,h in hits.items()},truth),
                    live_notes=boundary({x["stamp"]:x["nll"] for x in y["ranking"]},truth),
                    changed_note_inputs=changed_ids))
            if "follow" in y:
                name = y["answer"]
                if name is None:
                    assert y["follow"]==dict(field="city",fact=None,status="skipped")
                    continue
                text = docs[hits[new]["stamp"]][0]
                assert text==y["passages"][0]["body"] and name in q["pair"]
                assert re.search(r"\b"+re.escape(name)+r"\b",text) and y["proposals"]==[name,name]
                latest = max((v for v in visits if v["name"]==name and v["time"]<=y["at"]),key=lambda v:v["time"])
                assert y["follow"]["fact"]==dict(subject=name,field="city",value=latest["city"],stamp=latest["time"])
                c.update(accepted=1,wrong_source=new!=truth,correct=new==truth and name==q["pair"][q["base"]])
        assert seen==queries.keys()
        for key in ("requests","live_hit","same_source","same_four","accepted","correct","wrong_source"):
            assert c[key]==reference.get(key,0)
        del calls
    return report


if __name__=="__main__":
    print(json.dumps(check(*map(Path,sys.argv[1:])),indent=2))
