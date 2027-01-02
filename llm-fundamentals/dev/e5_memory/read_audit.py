"""F627 CPU audit of the event addresses, questions and saved decisions.

Recreate the F602 panel schedule without the reader, encoder or F627 scorer.
The separate logit replay and cluster bootstrap check are outside this audit.
"""
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import random
import sys

import memory_boxes as boxes
from memory_cities import CITIES


AXES = ("panel", "order", "verb", "role", "assignment", "display")
TEXT = ("Text", "Empty", "ReverseText")
RECALL = ("Soft", "Reverse", "Fixed", "Unrelated", "Constant", "Nearest")
CONTROLS = ("Fixed", "Unrelated")
COMPARATORS = {*CONTROLS, "Text", "Nearest", "Constant"}


def check(ok, where):
    if not ok:
        raise ValueError(f"F627 audit mismatch at {where}")


def archive(pilot):
    """Reproduce F602's held-out pairs and random draws, including unused items."""
    rng = random.Random(10602 if pilot else 602)
    pool = boxes.partition(boxes.PEOPLE, "pilot" if pilot else "test")
    seen = set()
    panels, events, addresses = [], {}, {}
    while len(panels) < (16 if pilot else 128):
        pair = rng.choice(pool)
        color = rng.choice(boxes.COLORS)
        key = pair, color, rng.choice(boxes.OBJECTS)
        if key in seen:
            continue
        seen.add(key)
        names = rng.sample(pair, 2)
        panel = len(panels)
        panels.append(tuple(sorted(names)))
        for order, verb in product(range(2), repeat=2):
            x, y = names[order], names[1-order]
            event = (f"{x} received the {color} box from {y}." if verb else
                     f"{x} gave the {color} box to {y}.")
            address = addresses.setdefault(event, len(addresses))
            events[panel, order, verb] = event, address
    check(len(addresses) == (60 if pilot else 384), "distinct events")
    return panels, events


def requests(task, pilot, panels, events):
    """Build only visible later facts, the expected answers and arm pointers."""
    city = task == "city"
    rng = random.Random(1627 if pilot else 2627)
    for panel, names in enumerate(panels):
        others = list(range(panel+1, len(panels))) + list(range(panel))
        donor = next(i for i in others if set(names).isdisjoint(panels[i]))
        cities = rng.sample(CITIES, 2) if city else ()
        size = 2 if city else 1
        for order, verb, role, assignment, display in product(
                range(2), range(2), range(2), range(size), range(size)):
            event, index = events[panel, order, verb]
            opposite = events[panel, 1-order, verb][1]
            address = dict(Text=index, Empty=None, ReverseText=opposite, Soft=index, Reverse=opposite,
                           Fixed=events[panel, 0, verb][1], Unrelated=events[donor, order, verb][1],
                           Constant=0, Nearest=index)

            # Parse the transfer before consulting the new mapping.
            words = event.removesuffix(".").split()
            before, after = words[0], words[-1]
            if words[1] == "received":
                before, after = after, before
            owner = after if role else before
            when = "after" if role else "before"
            question = f"Who had the box {when} the transfer? "
            if city:
                visits = dict(zip(names, cities[::-1] if assignment else cities))
                lines = [f"{n} visited {visits[n]}." for n in (names[::-1] if display else names)]
                suffix = "\n".join(lines + [
                    question + "Which city did that person visit? Reply with just the city name."])
                gold = visits[owner]
            else:
                suffix = question + "Reply with just the person's name."
                gold = owner
            coords = panel, order, verb, role, assignment, display
            yield coords, event, suffix, gold, address


def inspect(rows, task, pilot, panels, events, arms):
    width = 8 if task == "owner" else 32
    check(len(rows) == width * len(panels), (task, "coverage"))
    saved_top = "top" in rows[0]
    expected = requests(task, pilot, panels, events)
    for i, (row, spec) in enumerate(zip(rows, expected, strict=True)):
        coords, event, suffix, gold, address = spec
        where = ("pilot" if pilot else "test", task, coords)
        check(all(type(row[k]) is int and row[k] == v for k, v in zip(AXES, coords)),
              (where, "coordinates"))
        for key, value in (("event", event), ("suffix", suffix), ("gold", gold)):
            check(row[key] == value, (where, key, row[key], value))
        check(row["address"].keys() == address.keys() and row["pred"].keys() == set(arms),
              (where, "arms"))
        check(("top" in row) == saved_top and (not saved_top or row["top"].keys() == set(arms)),
              (where, "logit coverage"))
        for arm, want in address.items():
            got = row["address"][arm]
            check(type(got) is type(want) and got == want, (where, arm, "address", got, want))
        for arm, value in row["pred"].items():
            check(value is None or isinstance(value, str), (where, arm, "prediction"))
            if saved_top:
                ids, (first, second) = row["top"][arm]
                check(len(ids) == len(set(ids)) == 2 and all(type(j) is int and j >= 0 for j in ids)
                      and math.isfinite(first) and math.isfinite(second) and first >= second
                      and (value is None) == (first == second), (where, arm, "top two or tie"))
        other = rows[i ^ (width//2)]
        check(suffix == other["suffix"] and gold != other["gold"], (where, "actor swap"))
        check(row["pred"]["ReverseText"] == other["pred"]["Text"], (where, "text reversal"))
        if "Soft" in arms:
            check(row["pred"]["Reverse"] == other["pred"]["Soft"], (where, "soft reversal"))
    return width


def recount(rows, arm, width):
    hits = {i for i, row in enumerate(rows) if row["pred"][arm] == row["gold"]}
    full = {i//width for i in range(0, len(rows), width) if hits.issuperset(range(i, i+width))}
    counts = dict(rows=len(hits), panels=len(full), n=len(rows))
    for key in AXES[1:]:
        if key in ("assignment", "display") and width == 8:
            continue
        counts[key] = [sum(rows[i][key] == v for i in hits) for v in (0, 1)]
    offset = width//2
    counts["reversal_pairs"] = sum((i ^ offset) in hits for i in hits)//2
    counts["against_reversed"] = sum(row["pred"][arm] == rows[i ^ offset]["gold"]
                                     for i, row in enumerate(rows))
    prompts = [(r["event"], r["suffix"]) for r in rows]
    panels = [frozenset(prompts[i:i+width]) for i in range(0, len(rows), width)]
    missed = {p for i, p in enumerate(prompts) if i not in hits}
    failed = {p for i, p in enumerate(panels) if i not in full}
    counts.update(distinct_prompts=len(set(prompts)), distinct_rows=len(set(prompts)-missed),
                  distinct_panels=len(set(panels)), distinct_complete=len(set(panels)-failed))
    return counts, full


def qualify(scores, n, panels, task):
    text, empty = scores["Text"], scores["Empty"]
    return dict(overall=100*text["rows"] >= 85*n,
                verb=100*min(text["verb"]) >= 75*(n//2),
                role=100*min(text["role"]) >= 75*(n//2),
                panels=(2 if task == "owner" else 4)*text["panels"] >= panels,
                reversal=100*text["reversal_pairs"] >= 70*(n//2),
                empty=2*empty["rows"] <= n and empty["panels"] == 0)


def audit(section, task, pilot, panels, events):
    arms = TEXT + RECALL if "Soft" in section["scores"] else TEXT
    rows = section["rows"]
    width = inspect(rows, task, pilot, panels, events, arms)
    scores, solved = {}, {}
    check(section["scores"].keys() == set(arms), (task, "score arms"))
    for arm in arms:
        scores[arm], solved[arm] = recount(rows, arm, width)
        for key in ("rows", "panels"):
            value = section["scores"][arm][key]
            check(type(value) is int and value == scores[arm][key], (task, arm, key))
        for key in scores[arm].keys() & section["scores"][arm].keys():
            check(scores[arm][key] == section["scores"][arm][key], (task, arm, key))
    gates = qualify(scores, len(rows), len(panels), task)
    qualified = all(gates.values())
    check(section["qualified"] is qualified, (task, "qualification", gates))
    result = dict(rows=len(rows), panels=len(panels), scores=scores, gates=gates,
                  qualified=qualified, passed=None, pairs={})
    check(("Soft" in arms) == (not pilot and qualified), (task, "recall admission"))
    if pilot or not qualified:
        check(section["passed"] is None and section["pairs"] == {}, (task, "unscored claims"))
        return result

    soft = solved["Soft"]
    retained = len(soft & solved["Text"])
    result.update(retained=retained, gained_over_text=len(soft-solved["Text"]),
                  lost_from_text=len(solved["Text"]-soft))
    check(section["pairs"].keys() == COMPARATORS, (task, "comparators"))
    for arm, saved in section["pairs"].items():
        gained, lost = len(soft-solved[arm]), len(solved[arm]-soft)
        check((saved["gained"], saved["lost"]) == (gained, lost), (task, arm, "pair counts"))
        same = len(soft & solved[arm])
        if "retained" in saved:
            check(saved["retained"] == same, (task, arm, "retained"))
        if "clusters" in saved:
            check(saved["clusters"] == len(set(panels)), (task, arm, "clusters"))
        lo, hi = saved["ci95_pp"]
        check(math.isfinite(lo) and math.isfinite(hi) and -100 <= lo <= hi <= 100,
              (task, arm, "interval"))
        result["pairs"][arm] = dict(gained=gained, lost=lost, retained=same, reported_lower_pp=lo)
    criteria = dict(rows=100*scores["Soft"]["rows"] >= 70*len(rows),
                    retained=2*retained >= len(solved["Text"]),
                    bounds=all(result["pairs"][a]["reported_lower_pp"] > 0 for a in CONTROLS))
    passed = qualified and all(criteria.values())
    check(section["passed"] is passed, (task, "decision", criteria))
    result.update(criteria=criteria, passed=section["passed"])
    return result


def run(out, spec):
    plan = spec.with_suffix(".md")
    paths = dict(spec=spec, plan=plan, pilot=out/"pilot.json", test=out/"test.json")
    raw = {key: path.read_bytes() for key, path in paths.items()}
    hashes = {key: sha256(contents).hexdigest() for key, contents in raw.items()}
    contract = json.loads(raw["spec"])
    check(contract["id"] == "memory-reader" and contract["plan_sha256"] == hashes["plan"],
          "frozen plan")
    report = dict(sha256=hashes, ci_source="reported bounds only")
    seen = {tuple(sorted(pair)) for pair in boxes.partition(boxes.PEOPLE, "train")}
    tasks = {"owner", "city"}
    for split in ("pilot", "test"):
        data = json.loads(raw[split])
        pilot = split == "pilot"
        if not pilot and data["owner"]["qualified"] is False:
            tasks = {"owner"}  # Main reader checks stop at the first unqualified task.
        check(data.keys() == tasks, (split, "admitted tasks"))
        panels, events = archive(pilot)
        event_file = out/(split+"_events.json")
        if event_file.exists():
            payload = event_file.read_bytes()
            hashes[split+"_events"] = sha256(payload).hexdigest()
            archive_text = list(dict.fromkeys(event for event, _ in events.values()))
            check(json.loads(payload) == archive_text, (split, "archive order"))
        check(seen.isdisjoint(panels), (split, "name-pair isolation"))
        seen.update(panels)
        report[split] = {task: audit(section, task, pilot, panels, events)
                         for task, section in data.items()}
        report[split+"_archive"] = dict(pairs=len(set(panels)), occurrences=len(events),
                                        distinct=len(set(events.values())))
        if pilot:
            check(report["pilot"]["owner"]["qualified"], "test after failed owner pilot")
            if not report["pilot"]["city"]["qualified"]:
                tasks.remove("city")
    (out/"audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for task, result in report["test"].items():
        print("F627 verified", task, result["rows"], "rows, qualified", result["qualified"],
              "retained", result.get("retained"), "pass", result["passed"])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python -B -m e5_memory.read_audit OUT SPEC")
    run(*map(Path, sys.argv[1:]))
