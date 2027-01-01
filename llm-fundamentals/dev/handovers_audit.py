"""Independent CPU recount of F603 from textual events and recorded model outputs.

Use short per-activity lists, no online index or model. Recount reported node
visits within a height bound. Re-running model outputs is make verify's job.
"""
from collections import Counter, defaultdict
from pathlib import Path
import json
import math
import random
import sys

ARMS = ("record", "english", "grammar", "position", "off", "stale")
STORES = ("record", "grammar", "position")
ASK = ("initial", "middle", "current", "city")
FAMILIES = {"original": ("gave", "received"), "novel": ("handed", "took")}


def unpack(row, journal):
    """Validate the original text and derive literal values independently."""
    events = row["events"]
    assert len(events) == 12 and len(journal) == 16
    bank, pattern = defaultdict(list), []
    for i, entry in enumerate(journal):
        version, stamp, key, payload, text, writer, mode = entry
        assert version == 1 and stamp == row["base"] + i + 1
        assert key[0] == row["activity"] and text.endswith(".")
        e = events[i] if i < 12 else events[4 + i % 2]
        if i >= 14:
            e = e["challenge"]
        assert text == e["text"]
        if i < 12:
            assert e["stamp"] == stamp
        w = text[:-1].split()
        if i in (0, 1, 2, 3, 6, 7):
            person, verb, prep, city = w
            assert (verb, prep) == ("is", "in") and mode == "update"
            assert key[1:] == ["visit", person] and payload == [city] and writer == "visit"
            exact = position = payload
        elif i in (10, 11):
            _, color, _, _, _, _, item, _ = w
            assert text == f"The {color} box has contained the {item} throughout."
            assert key[1:] == ["contains", item] and payload == [color] and writer == "contains"
            exact = position = payload
        else:
            x, verb, _, color, _, prep, y = w
            step = 2 if i in (8, 9) else 1
            assert e["step"] == step and key[1:] == ["transfer", color, str(step)]
            assert payload == e["prediction"] and writer == e["writer"] and len(payload) == 2
            pos = FAMILIES[row["family"]].index(verb)
            assert prep == ("to", "from")[pos] and text == f"{x} {verb} the {color} box {prep} {y}."
            position = [x, y]
            exact = [x, y] if prep == "to" else [y, x]
            if i < 12:
                assert e["verb"] == verb and e["truth"] == exact
        assert mode == ("update" if key[1] == "visit" else "report")
        bank[tuple(key[1:])].append((stamp, dict(record=payload, grammar=exact, position=position)))
        if i < 12:
            pattern.append((key[1:], exact))
    for i in (4, 8):
        assert {events[j]["verb"] for j in (i, i+1)} == set(FAMILIES[row["family"]])
    assert len({s[1][0] for s in pattern if s[0][0] == "visit"}) == 6
    assert len({s[0][1] for s in pattern[:4]}) == 4
    for key, entries in bank.items():
        if key[0] == "transfer" and key[-1] == "1":
            first, duplicate, conflict = entries
            assert first[1] == duplicate[1] and first[1]["grammar"] != conflict[1]["grammar"]
    return bank, pattern


def check(bank, day, time, arm, response, item, ask, color_only=False):
    """Match every read to the evidence available at its reported time."""
    reads = iter(response["trace"])
    evidence = []
    source = "record" if arm == "stale" else arm

    def lookup(*key, at=time):
        rows = [(s, fields[source]) for s, fields in bank.get(key, ()) if s <= at]
        if not rows:
            status, ids, value = "missing", [], []
        elif key[0] == "transfer" and rows[-1][1] != rows[0][1]:
            status, ids, value = "conflict", [rows[-2][0], rows[-1][0]], []
        else:
            status, ids, value = "ok", [rows[-1][0]], rows[-1][1]
        t = next(reads)
        assert t["key"] == [day, *key] and t["at"] == at and t["status"] == status
        assert t["stamps"] == ids and t["value"] == value
        assert type(t["visits"]) is int and int(time > 0) <= t["visits"] <= 2 * time.bit_length()
        evidence.extend(ids)
        if not value:
            raise LookupError(status + "-" + key[0])
        return value

    def read(round_id, side):
        result = lookup("transfer", color, round_id)[side]
        if not result:
            raise LookupError("unreadable-role")
        return result

    try:
        color = item if color_only else lookup("contains", item)[0]
        if ask == "middle":
            result = read("1", 1)
            if result != read("2", 0):
                raise LookupError("conflict-handoff")
        elif ask == "current":
            result = read("2", 1)
        else:
            result = read("1", 0)
            if ask == "city":
                name = result
                result = lookup("visit", name)[0]
                if arm == "stale":
                    result = lookup("visit", name, at=evidence[-1]-1)[0]
        status = "ok"
    except LookupError as error:
        # Deliberate semantic failures must have a matching, explicit status.
        if type(error) != LookupError:
            raise
        status, result = str(error), None
    assert list(reads) == [] and response["status"] == status and response["answer"] == result
    return result, evidence


def history(row, journal):
    day, at = row["activity"], row["at"]
    assert at == row["base"] + 12
    bank, pattern = unpack(row, journal)
    questions = row["questions"]
    assert len(questions) == 8 and len({q["item"] for q in questions}) == 2
    assert set(row["probes"]) == {"missing", "conflicting", "duplicate"}
    for i, q in enumerate(questions):
        ask, item = q["ask"], q["item"]
        assert ask == ASK[i % 4] and item == questions[i//4*4]["item"]
        assert set(q["arms"]) == set(ARMS)
        for arm, response in q["arms"].items():
            if arm == "english":
                assert response == dict(trace=[], status="output", answer=q["english"])
                continue
            value, chain = check(bank, day, 0 if arm=="off" else at, arm, response, item, ask)
            if arm == "grammar":
                assert value and q["gold"] == value and q["path"] == chain
        supplied = [journal[stamp-row["base"]-1][3] for stamp in q["path"]]
        role = supplied[1][int(ask in ("middle", "current"))]
        if ask == "middle" and (not role or role != supplied[2][0]):
            role = None
        if ask == "city":
            role = supplied[2][0]  # supplied true city address, even on a wrong owner
        assert q["supplied"] == role
    for probe, offset in (("missing", -4), ("duplicate", 2), ("conflicting", 4)):
        assert set(row["probes"][probe]) == set(STORES)
        for arm, cases in row["probes"][probe].items():
            assert len(cases)==2
            for i, response in enumerate(cases):
                if probe == "missing":
                    check(bank, day, at+offset, arm, response, pattern[i+4][0][1], "current", True)
                else:
                    check(bank, day, at+offset, arm, response, questions[4*i]["item"], "initial")
    return pattern


def pairing(rows, patterns):
    for j in range(0, len(rows), 4):
        a, b, c, d = patterns[j:j+4]
        assert a == c and b == d
        for k in range(12):
            key, people = a[k]
            if k in (4, 5):
                assert b[k] == (key, [a[9-k][1][0], people[1]])
                assert a[k] != b[k]
            else:
                assert a[k] == b[k]
        for i in range(j, j+4):
            counterpart = rows[i ^ 1]
            for k in (4, 5):
                other = counterpart["events"][k]
                ch = rows[i]["events"][k]["challenge"]
                assert ch == {s:other[s] for s in ("step","text","prediction","writer")}
            for q, pair_q in zip(rows[i]["questions"], counterpart["questions"], strict=True):
                assert q["item"] == pair_q["item"]
                assert (q["gold"] == pair_q["gold"]) == (q["ask"] in ("middle","current"))


def recount(rows):
    """Fail a panel on *any* wrong answer or wrong path."""
    n = len(rows)//2
    qs = [q for row in rows for q in row["questions"]]
    summary, complete, errors = {}, {}, Counter()
    for arm in ARMS:
        correct = bad_path = refusals = 0
        lost = set()
        visits = []
        counts = dict.fromkeys(ASK, 0)
        for k,q in enumerate(qs):
            a = q["arms"][arm]
            trace = a["trace"]
            stamps = [t for h in trace for t in h["stamps"]]
            visits.extend(h["visits"] for h in trace)
            refusals += a["answer"] is None
            if a["answer"] == q["gold"]:
                correct += 1
                if arm == "english" or stamps == q["path"]:
                    counts[q["ask"]] += 1
                    continue
                bad_path += 1
            lost.add(k//16)
            if arm == "record":
                if q["ask"] == "middle":
                    errors["second-before" if len(trace) == 3 and trace[1]["value"][1] == q["gold"]
                           else "first-after"] += 1
                else:
                    errors[dict(initial="first-before", current="second-after",
                                city="initial-to-city")[q["ask"]]] += 1
        complete[arm] = set(range(n)) - lost
        summary[arm] = dict(correct=correct, strict=correct-bad_path, refused=refusals,
                            complete=n-len(lost), by_question=counts, lookups=len(visits),
                            visits=sum(visits), max_visits=max(visits, default=0))
    ok = len(qs) - sum(errors.values())
    if ok:
        errors["ok"] = ok
    roles, probes = {}, dict(missing=0, duplicate=0, conflicting=0)
    for row in rows:
        for e in row["events"]:
            if "verb" in e:
                x = roles.setdefault(e["verb"], [0, 0, 0])
                for j in (0, 1):
                    x[j] += e["truth"][j] == e["prediction"][j]
                x[2] += 1
        for name, cases in row["probes"].items():
            for i, response in enumerate(cases["record"]):
                if name == "duplicate":
                    probes[name] += response["answer"] == row["questions"][4*i]["gold"]
                elif name == "missing":
                    probes[name] += response["status"] == "missing-transfer"
                else:
                    probes[name] += response["status"] == "conflict-transfer"
    plus = complete["record"] - complete["english"]
    minus = complete["english"] - complete["record"]
    diffs = [(i in plus) - (i in minus) for i in range(n)]
    draw = random.Random(6030).random
    trials = sorted(sum(diffs[int(n*draw())] for _ in range(n)) for _ in range(5000))
    gain = [value/n for value in (len(plus)-len(minus), trials[124], trials[4875])]
    return dict(n=len(qs), pairs=n, by_arm=summary, failures=dict(errors), roles=roles,
                probes=probes, probe_n=4*n, improved=len(plus), lost=len(minus), gain=gain,
                supplied=sum(q["supplied"] == q["gold"] for q in qs))


def tamper(row, journal):
    q = row["questions"][3]
    count = 0
    for obj, key, wrong in ((q, "path", []), (q, "gold", "bogus"),
                            (q["arms"]["record"]["trace"][1], "at", row["at"]+1),
                            (q["arms"]["record"]["trace"][0], "stamps", [0]),
                            (row["probes"]["missing"]["record"][0], "status", "ok"),
                            (journal[0], 1, 0), (journal[4], 3, ["wrong", "pair"])):
        old, obj[key] = obj[key], wrong
        try:
            history(row, journal)
        except AssertionError:
            count += 1
        else:
            raise AssertionError(f"accepted corruption of {key}")
        finally:
            obj[key] = old
    return count


def costs(rows, journal, folder):
    info = json.loads((folder/"timing.json").read_text())
    assert info["observations"] == len(journal)
    assert info["bytes"] == (folder/"journal.jsonl").stat().st_size
    events = [e for row in rows for e in row["events"] if "step" in e]
    for e in events:
        assert e["writer"] == "qwen2.5-3b/" + info["revision"] + "/f602"
        assert [t["answer"] for t in e["tokens"]] == e["prediction"]
    for row in rows:
        assert all(q["token"]["answer"] == q["english"] for q in row["questions"])
    controls = {"record":[t for e in events for t in e["tokens"]],
                "english":[q["token"] for row in rows for q in row["questions"]]}
    tokens = {}
    for arm, calls in controls.items():
        stats = info["cost"][arm]
        assert stats["calls"] == len(calls) == 8*len(rows)
        assert stats["positions"] == sum(c["width"] for c in calls)
        ties = 0
        for c in calls:
            high, low = c["logits"]
            assert math.isfinite(high) and math.isfinite(low) and high >= low
            assert len(set(c["ids"])) == 2 and c["width"] > 0
            if high == low:
                assert c["answer"] == ""
                ties += 1
            else:
                assert tokens.setdefault(c["ids"][0], c["answer"]) == c["answer"]
        assert ties == stats["ties"]
    aux = info["cost"]["auxiliary"]
    assert aux["cache_hits"] == 8*len(rows)
    assert aux["positions_if_uncached"] == sum(
        2*t["width"] for e in events if e["step"] == 1 for t in e["tokens"])


def audit(folder, pairs):
    def lines(file):
        with (folder/file).open() as stream:
            return [json.loads(line) for line in stream]

    rows, journal = lines("rows.jsonl"), lines("journal.jsonl")
    assert len(rows) == pairs*4 and len(journal) == 16*len(rows)
    patterns = []
    for i, row in enumerate(rows):
        assert (row["family"], row["variant"], row["pair"]) == (list(FAMILIES)[i//2%2], i%2, i//4)
        assert row["base"] == 16*i and row["activity"] == f"day-{i+1}"
        patterns.append(history(row, journal[16*i:16*i+16]))
    pairing(rows, patterns)
    costs(rows, journal, folder)
    result = {family:recount([r for r in rows if r["family"]==family]) for family in FAMILIES}
    assert result == json.loads((folder/"scores.json").read_text()), result
    count = tamper(rows[0], journal[:16])
    print(folder.name, len(journal), "facts,", len(rows)*8, "questions, all arms and intervals matched,",
          count, "corruptions rejected")
    return {entry[2][-1] for entry in journal if entry[2][1] == "visit"}


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run audit with assertions enabled")
    root = Path(sys.argv[1])
    assert audit(root/"pilot", 8).isdisjoint(audit(root/"run", 64))
