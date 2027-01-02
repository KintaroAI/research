"""F629 CPU audit of literal generated-name reuse and display-order sensitivity.

The first emitted ID is independently checked against F627 by bridge_audit.
The tokenizer's saved vocabulary supplies the spaced ID and decodes first ties.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

from . import bridge_audit


PRONOUN = "Which city did that person visit? Reply with just the city name."
COMMON = (*bridge_audit.AXES, "event", "suffix", "gold", "address", "person", "first", "emitted")


def check(ok, where):
    if not ok:
        raise ValueError(f"F629 audit mismatch at {where}")


def verify_cues(rows, vocabulary, arms):
    for i, row in enumerate(rows):
        check(all(row[key].keys() == arms for key in ("cue", "inserted", "question")),
              (i, "cue arms"))
        visits = row["suffix"].splitlines()
        check(len(visits) == 3 and visits[2].endswith("? " + PRONOUN), (i, "original city prompt"))
        for arm in arms:
            source = str(row["emitted"][arm])
            check(source in vocabulary, (i, arm, "unknown generated ID", source))
            entry = vocabulary[source]
            word = entry["word"]
            first = row["first"][arm]
            check(isinstance(word, str) and word and row["cue"][arm] == word and
                  (first is None or first == word), (i, arm, "literal generated word"))
            check(type(entry["spaced"]) is int and entry["spaced"] >= 0 and
                  type(row["inserted"][arm]) is int and row["inserted"][arm] == entry["spaced"],
                  (i, arm, "spaced ID"))
            # Construct the question solely from the emitted token, including
            # incorrect names and ties. Never repair it from the visit list.
            question = PRONOUN.replace("that person", word)
            check(row["question"][arm] == question, (i, arm, "question"))
            check(question == rows[i ^ 1]["question"][arm] == rows[i ^ 2]["question"][arm],
                  (i, arm, "changed with display or assignment"))


def hits(rows, arm):
    raw = {i for i, r in enumerate(rows) if r["pred"][arm] == r["gold"]}
    final = {i for i in raw if rows[i]["first"][arm] is not None}
    panels = {j//32 for j in range(0, len(rows), 32) if final.issuperset(range(j, j+32))}
    return dict(raw=raw, final=final, panels=panels)


def display(rows, arm, explicit=True):
    """Count first/second displayed choices independently of the answer key."""
    n = len(rows)
    selected, mentioned, words = Counter(), Counter(), Counter()
    predictions = [row["pred"][arm] for row in rows]
    for i, r in enumerate(rows):
        lines = r["suffix"].splitlines()[:2]
        people, cities = zip(*(line.removesuffix(".").split(" visited ") for line in lines))
        for j in (0, 1):
            selected[j] += predictions[i] == cities[j]
        if explicit:
            word = r["cue"][arm]
            words[word] += 1
            for j in (0, 1):
                mentioned[j] += word == people[j]
    same = sum(predictions[i] == predictions[i+1] for i in range(0, n, 2))
    scores = hits(rows, arm)
    result = dict(n=n, display=[selected[0], selected[1]], unlisted=n-sum(selected.values()),
                  display_pairs=n//2, invariant=same, changed=n//2-same,
                  both_correct=sum(i in scores["final"] and i+1 in scores["final"]
                                   for i in range(0, n, 2)))
    for kind in ("raw", "final"):
        indices = scores[kind]
        result[kind] = len(indices)
        result[kind+"_accuracy"] = len(indices)/n
        result[kind+"_by_display"] = [sum(rows[i]["display"] == j for i in indices) for j in (0, 1)]
    if explicit:
        result.update(questions=dict(words), named_position=[mentioned[0], mentioned[1]],
                      named_neither=n-sum(mentioned.values()))
    return result


def pilot_comparison(before, after):
    for i, (old, new) in enumerate(zip(before, after, strict=True)):
        for key in COMMON:
            check(old[key] == new[key], (i, "changed pilot input", key))
    comparison = {}
    for arm in sorted(bridge_audit.BASIC):
        old, new = hits(before, arm), hits(after, arm)
        paired = {key: dict(previous=len(old[key]), current=len(new[key]),
                            gained=len(new[key]-old[key]), lost=len(old[key]-new[key]),
                            retained=len(old[key] & new[key])) for key in old}
        paired["changed_answers"] = sum(x["pred"][arm] != y["pred"][arm]
                                        for x, y in zip(before, after, strict=True))
        comparison[arm] = paired
    return comparison


def run(prior, prev, out, spec):
    hashes = {}

    def read(path, key):
        raw = path.read_bytes()
        hashes[key] = sha256(raw).hexdigest()
        return json.loads(raw)

    owners = read(prior/"pilot.json", "prior_pilot")["owner"]["rows"]
    previous = read(prev/"pilot.json", "previous_pilot")
    old = bridge_audit.audit(owners, previous, True)
    check(not old["qualified"], "expected the failed F628 pilot")
    old["display"] = {a: display(previous["rows"], a, False) for a in old["scores"]}

    vocabulary = read(out/"vocabulary.json", "vocabulary")
    diagnostics = {}
    for split in ("pilot", "test"):
        path = out/(split+".json")
        if split == "test" and not path.exists():
            break
        section = read(path, split)
        rows = section["rows"]
        arms = section["scores"].keys()
        verify_cues(rows, vocabulary, arms)
        if split == "pilot":
            comparison = pilot_comparison(previous["rows"], rows)
        diagnostics[split] = {a: display(rows, a) for a in arms}

    # Keep the full F628 validation, including reversed outputs, admission,
    # cluster intervals and the independent reconstruction of the visit grid.
    bridge_audit.run(prior, out, spec)
    path = out/"audit.json"
    report = json.loads(path.read_bytes())
    for key, digest in hashes.items():
        if key in report["sha256"]:
            check(report["sha256"][key] == digest, ("input changed during audit", key))
    report["sha256"].update(hashes)
    for split, details in diagnostics.items():
        for arm, stats in details.items():
            checked = report[split]["scores"][arm]
            check(all(stats[k] == checked[k] for k in ("raw", "final")), (split, arm, "accuracy"))
        report[split]["display"] = details
    report.update(previous_pilot=old, pilot_comparison=comparison)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("F629 verified explicit questions and spaced IDs. Pilot Text", comparison["Text"]["final"])


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit("usage: python -B -m e5_memory.explicit_audit PRIOR PREV OUT SPEC")
    run(*map(Path, sys.argv[1:]))
