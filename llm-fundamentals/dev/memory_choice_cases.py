"""F604 stimuli and oracle. Labels never cross into Browsing."""
from hashlib import sha256
import json
from pathlib import Path

from continuous import Journal
from memory_policy import Request, Browsing, choose, response_prompt

FILES = {
    "pilot": ("fefe59e2e6f499207fa25dab8345e5d1a02e4465445a0b82136ccf75148a941d",
              "2c6c5ca6c328eb0074dd7004472642dd5ad385d7babeef84bdb32a567eff4d2a"),
    "run": ("b73243448be9ea52b15103c57cecf4e60c4aab43f381e9a678fc6ce4f48741b0",
            "3ce56aa73a82382c8038f5295ef0f99fc760419814e238f0ee3532356170158a")
}
VALID = ("initial","middle","current","city")
KINDS = VALID + ("missing","conflict")
QUESTIONS = {
    "initial": "Who originally owned the {item} before round 1?",
    "middle": "Who owned the {item} between rounds? Confirm using both rounds.",
    "current": "Who owns the {item} after round 2?",
    "city": "In what city is the original owner of the {item} now?"
}


def dataset(folder):
    folder = Path(folder)
    for name, digest in zip(("rows.jsonl","journal.jsonl"), FILES[folder.name], strict=True):
        assert sha256((folder/name).read_bytes()).hexdigest() == digest
    return [json.loads(s) for s in (folder/"rows.jsonl").read_text().splitlines()]


def make_cases(records, store):
    for r in records:
        for q in r["questions"]:
            spec = dict(family=r["family"], pair=r["pair"], activity=r["activity"],
                        item=q["item"], at=r["at"], question=QUESTIONS[q["ask"]].format(item=q["item"]))
            path = q["path"]
            yield dict(spec, kind=q["ask"], gold=q["gold"], required=path, scripted=q["arms"]["record"]["answer"])
            if q["ask"] == "current":
                yield dict(spec,kind="missing", gold="Unknown", required=[path[0]])
            if q["ask"] == "initial":
                # The identical first handover was repeated immediately
                # before a conflicting report, in the same box order.
                first = path[1]+8
                yield dict(spec,kind="conflict", at=r["at"]+4, gold="Unknown",
                           required=[path[0],first,first+2])


def query(case):
    return Request(*(case[k] for k in ("activity","item","question","at")))


def supplied(store, case):
    """The reference reader gets exact addresses, even when a role is unreadable."""
    if case["kind"] in ("missing","conflict"):
        b = Browsing(store,query(case), hide_second=case["kind"]=="missing")
        b.take("transfer 2" if case["kind"]=="missing" else "transfer 1")
        return b.hits
    return [store.read(store.source(i).key,case["at"]) for i in case["required"]]


def stamp_match(case, trace):
    if any(t["at"] != case["at"] or t["key"][0] != case["activity"] for t in trace):
        return False
    stamps = {x for t in trace for x in t["stamps"]}
    if not set(case["required"]).issubset(stamps):
        return False
    if case["kind"] in ("missing","conflict"):
        kind = case["kind"]
        round_id = "2" if kind=="missing" else "1"
        key = [case["activity"], "transfer", trace[0]["value"][0], round_id]
        return any(t["key"] == key and t["status"] == kind for t in trace)
    return True


def literal_store(records):
    from handover_stream import observe
    store = Journal()
    for r in records:
        first = [x for x in r["events"] if x.get("step")==1]
        for event in r["events"] + first + [x["challenge"] for x in first]:
            observe(store, r["activity"], event["text"], step=event.get("step"))
    return store


def setup(records, cases, store):
    from collections import Counter
    from handover_stream import answer
    oracle = literal_store(records)
    counts = Counter()
    for i,c in enumerate(cases):
        kind = c["kind"]
        b = Browsing(oracle, query(c), hide_second=kind=="missing")
        for op in {"initial":[1],"current":[2],"middle":[1,2],
                   "missing":[2],"conflict":[1],"city":[1,"name"]}[kind]:
            action = ("visit " + b.hits[1].value[0] if op == "name" else f"transfer {op}")
            assert action in b.menu(701+i)[0]
            b.take(action)
            counts["menu"] += 1
        assert stamp_match(c,b.trace)
        assert stamp_match(c,[h.trace() for h in supplied(store,c)])
        assert c["question"] in response_prompt(c["question"], b.hits)
        assert all(h.at == c["at"] and all(j <= h.at for j in h.stamps) for h in b.hits)
        if kind in VALID:
            assert answer(oracle,c["activity"],c["item"],kind,c["at"])["answer"] == c["gold"]
        else:
            assert b.hits[-1].status == kind and c["gold"]=="Unknown"
        if kind == "city":
            last = b.hits[-1]
            old = oracle.read(last.key,last.stamps[0]-1)
            assert old.status=="ok" and old.value != last.value
            counts["past"] += 1
        counts[kind] += 1
        counts["grammar"] += 1
    for i in range(0,len(records),2):
        a,b = records[i:i+2]
        for u,v in zip(a["questions"],b["questions"],strict=True):
            assert (u["gold"]!=v["gold"]) == (u["ask"] in ("initial","city"))
            counts["paired"] += 1
    b = Browsing(store,query(cases[0]))
    for action in ("bogus","transfer 1","transfer 1"):
        try:
            b.take(action)
        except ValueError:
            counts["damaged"] += 1
    assert choose(["a","b"], [0.,0.]) is None
    assert stamp_match(cases[0], b.trace)
    assert not stamp_match(cases[0], b.trace[:1])
    assert not stamp_match(cases[0],[dict(t,at=t["at"]+1) for t in b.trace])
    counts["damaged"] += 3
    return counts
