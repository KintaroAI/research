"""Execute one chronological history. Scoring labels are only used by the evaluator."""
from collections import Counter
from itertools import groupby
import random
import statistics

from continuous import Journal
from handover_stream import TRANSFER, literal, answer, proof, observe, semantic
from handover_cases import FAMILIES, QUESTIONS

ARMS = ["record", "english", "grammar", "position", "off", "stale"]


def present(stores, activity, event):
    text, step = event["text"], event.get("step")
    for arm, store in stores.items():
        if not step or arm == "grammar":
            observe(store, activity, text, step=step)
        else:
            roles = event["prediction"] if arm == "record" else literal(text, True)
            observe(store, activity, text, step=step, roles=roles,
                    writer=event["writer"] if arm == "record" else "position")


def replay(records, journal):
    stores = dict(record=journal, grammar=Journal(), position=Journal())
    empty = Journal()
    assert journal.clock == 0
    for r in records:
        activity = r["activity"]
        r["base"] = journal.clock
        r["probes"] = {}
        first = [e for e in r["events"] if e.get("step") == 1]
        for e in r["events"]:
            if e.get("step") == 2 and "missing" not in r["probes"]:
                # At this time the objects are still unknown. The visible
                # colors come from the preceding reports, never the suffix.
                colors = [TRANSFER.fullmatch(f["text"])[3] for f in first]
                r["probes"]["missing"] = {
                    arm: [answer(store, activity, c, "current", by_color=True) for c in colors]
                    for arm, store in stores.items()}
            present(stores, activity, e)
            e["stamp"] = journal.clock
        r["at"] = journal.clock
        for q in r["questions"]:
            args = (activity, q["item"], q["ask"])
            arms = {k: answer(s, *args) for k,s in stores.items()}
            arms["stale"] = answer(journal, *args, stale=True)
            arms["off"] = answer(empty, *args)
            arms["english"] = dict(answer=q["english"], status="output", trace=[])
            q["arms"] = arms
            q["path"] = [r["base"]+i for i in q["path"]]
            # Supplied address control uses the very same payloads.
            rows = [journal.source(i).value for i in q["path"]]
            field = rows[1][1] if q["ask"] in ("middle", "current") else rows[-1][0]
            if q["ask"] == "middle":
                field = field if field and field == rows[2][0] else None
            q["supplied"] = field
        for kind in ("duplicate", "conflicting"):
            for e in first:
                present(stores, activity, e if kind == "duplicate" else e["challenge"])
            r["probes"][kind] = {
                arm: [answer(store, activity, q["item"], "initial")
                      for q in r["questions"] if q["ask"] == "initial"]
                for arm, store in stores.items()}
    journal.index.validate()
    for r in records:
        for q in r["questions"]:
            old = answer(journal, r["activity"], q["item"], q["ask"], r["at"])
            assert semantic(q["arms"]["record"]) == semantic(old)
    return stores


def audit_restart(records, replayed):
    count = 0
    for r in records:
        for q in r["questions"]:
            old = answer(replayed, r["activity"], q["item"], q["ask"], r["at"])
            if semantic(q["arms"]["record"]) != semantic(old):
                raise ValueError("past evidence changed on reopening")
            count += 1
    return count


def strict(q, arm):
    a = q["arms"][arm]
    return a["answer"] == q["gold"] and (arm == "english" or proof(a) == q["path"])


def first_failure(q):
    a = q["arms"]["record"]
    if strict(q, "record"):
        return "ok"
    t = a["trace"]
    if not t or t[0]["stamps"] != q["path"][:1]:
        return "contents"
    if len(t) < 2 or t[1]["stamps"] != q["path"][1:2]:
        return "transfer"
    if q["ask"] == "city":
        if len(t) < 3 or t[2]["stamps"] != q["path"][2:]:
            return "initial-to-city"
        return "city"
    if q["ask"] == "middle" and len(t)==3 and t[1]["value"][1] == q["gold"]:
        return "second-before"
    return {"initial":"first-before", "middle":"first-after", "current":"second-after"}[q["ask"]]


def comparison(rows):
    """Pair before bootstrapping. Raw scores are counts, differences fractions."""
    by_pair = [list(items) for _,items in groupby(rows, key=lambda r:r["pair"])]
    assert all([r["variant"] for r in pair]==[0,1] for pair in by_pair)
    assert all(len(r["questions"]) == 8 for r in rows)
    assert all(len(r["events"]) == 12 for r in rows)
    groups = [[q for r in pair for q in r["questions"]] for pair in by_pair]
    qs = sum(groups, [])
    stats, wins = {}, {}
    for arm in ARMS:
        wins[arm] = [int(all(strict(q, arm) for q in g)) for g in groups]
        answered = sum(q["arms"][arm]["answer"] == q["gold"] for q in qs)
        visited = [t["visits"] for q in qs for t in q["arms"][arm]["trace"]]
        stats[arm] = dict(correct=answered, strict=sum(strict(q, arm) for q in qs),
            complete=sum(wins[arm]), refused=sum(q["arms"][arm]["answer"] is None for q in qs),
            by_question={k:sum(strict(q,arm) for q in qs if q["ask"]==k) for k in QUESTIONS},
            lookups=len(visited), visits=sum(visited), max_visits=max(visited, default=0))
    assert stats["grammar"]["strict"] == len(qs)
    assert stats["off"]["correct"] == 0
    delta = [a-b for a,b in zip(wins["record"], wins["english"], strict=True)]
    rng = random.Random(6030)
    boot = sorted(sum(rng.choices(delta, k=len(delta)))/len(delta) for _ in range(5000))
    roles = {}
    for r in rows:
        for e in r["events"]:
            if "step" in e:
                x = roles.setdefault(e["verb"], [0,0,0])
                x[0] += e["prediction"][0] == e["truth"][0]
                x[1] += e["prediction"][1] == e["truth"][1]
                x[2] += 1
    probes = Counter()
    for r in rows:
        for name, arms in r["probes"].items():
            for j,t in enumerate(arms["record"]):
                if name == "duplicate":
                    ok = t["answer"] == r["questions"][j*4]["gold"]
                else:
                    ok = t["status"] == ("missing-transfer" if name=="missing" else "conflict-transfer")
                probes[name] += int(ok)
    return dict(n=len(qs), pairs=len(groups), by_arm=stats, roles=roles,
                failures=dict(Counter(first_failure(q) for q in qs)),
                gain=[statistics.mean(delta),boot[124],boot[4875]],
                improved=delta.count(1), lost=delta.count(-1), probes=dict(probes),
                probe_n=2*len(rows), supplied=sum(q["supplied"]==q["gold"] for q in qs))


def score(records):
    return {family: comparison([r for r in records if r["family"]==family]) for family in FAMILIES}
