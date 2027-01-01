"""Admission checks on saved F603 pilot streams and the actual inference path."""
from copy import deepcopy
from collections import Counter

from handover_trial import strict
from handover_stream import literal


def attach_challenges(records):
    """Prepare only the later auxiliary reports. No main prediction sees the partner."""
    for i,r in enumerate(records):
        partner = records[i ^ 1]
        assert (r["pair"],r["family"]) == (partner["pair"],partner["family"])
        for e, other in zip(r["events"],partner["events"],strict=True):
            if e.get("step") == 1:
                assert e["text"] != other["text"]
                e["challenge"] = {k:other[k] for k in ("step","text","prediction","writer")}
            else:
                assert e["text"] == other["text"]


def check(records, stores, restarted, lengths, identities):
    counts = Counter()
    counts.update(restart=restarted, identities=identities, prompts=lengths)
    for r in records:
        assert r["at"] == r["base"] + 12
        truth = stores["grammar"]
        for e in r["events"]:
            if "step" in e:
                assert truth.source(e["stamp"]).value == tuple(e["truth"])
                reverse = e["verb"] in ("took","received")
                assert (literal(e["text"], True) != e["truth"]) == reverse
                counts["position"] += reverse
                for role in ("before","after"):
                    counts[e["verb"]+"-"+role] += 1
        for q in r["questions"]:
            assert strict(q,"grammar")
            counts["grammar"] += 1
            # Bypass the tree and dereference the exact literal witnesses.
            rows = [truth.source(i) for i in q["path"]]
            assert all(z.key[0] == r["activity"] for z in rows)
            selected = rows[-1].value[int(q["ask"]=="current")]
            if q["ask"] == "middle":
                assert selected == rows[1].value[1]
            assert selected == q["gold"]
            counts["supplied"] += 1
            if q["ask"] == "city":
                key = rows[-1].key
                old = truth.read(key, rows[-1].stamp-1)
                assert old.status == "ok" and old.value != rows[-1].value
                counts["stale"] += 1
        for probe, expected in (("missing","missing-transfer"),("conflicting","conflict-transfer"),("duplicate","ok")):
            for j, a in enumerate(r["probes"][probe]["grammar"]):
                assert a["status"] == expected
                if probe=="duplicate":
                    assert a["answer"] == r["questions"][j*4]["gold"]
                counts[probe] += 1
    counts["old-cutoff"] = sum(len(r["questions"]) for r in records)
    # Preserve the final text while damaging a witness and vice versa.
    for i in range(4):
        q = deepcopy(records[0]["questions"][i])
        q["arms"]["grammar"]["trace"][-1]["stamps"] = [0]
        assert not strict(q,"grammar")
        counts["damaged"] += 1
        q = deepcopy(records[0]["questions"][i])
        q["arms"]["grammar"]["answer"] = "wrong"
        assert not strict(q,"grammar")
        counts["damaged"] += 1
    return [dict(group=k,count=n,metric="errors",value=0) for k,n in counts.items()]
