"""CPU audit of F607. Run with SRC (F603) and OUT (F607).

Treat logged token widths and logits as observations. The GPU replay checks
inference. Reuse only the independent F606 audit for its unchanged controls,
source identities and reconstruction of the six paths from journal events.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
import re
import sys

from memory_program_audit import JOURNALS, LABELS, MAIN, PILOT, TARGETS, histories, lines, literal


# Decode each logit column directly in the recorded alphabetical order.
WORDS = ("Alice", "Ben", "Houston", "Jane", "Singapore", "Toronto")
KEYS = (
    ("initial-name", "middle-name", "middle-city", "current-name", "current-city", "initial-city"),
    ("current-name", "initial-name", "current-city", "middle-name", "initial-city", "middle-city"),
)
SHIFT = {"initial": "middle", "middle": "current", "current": "initial"}


def winner(log, labels):
    scores = log["scores"]
    assert len(scores) == len(labels) and all(type(x) in (int, float) and math.isfinite(x) for x in scores)
    assert type(log["width"]) is int and log["width"] > 0 and isinstance(log["raw"], str)
    peak = max(scores)
    word = labels[scores.index(peak)] if scores.count(peak) == 1 else None
    assert word == log["word"]
    if log["raw"] in labels:
        assert log["raw"] == word
    return word


def rotate(program):
    if program is not None:
        time, prop = program.split("-")
        return SHIFT[time] + "-" + prop


def decisions(row):
    model = row["model"]
    assert set(model) == {"examples", "concrete"}
    assert len(model["examples"]) == len(model["concrete"]) == 4
    components = [axis.get(winner(log, list(axis)))
                  for log, axis in zip(model["examples"], LABELS * 2)]
    examples = [a + "-" + b if a and b else None for a, b in (components[:2], components[2:])]
    concrete = []
    for index, log in enumerate(model["concrete"]):
        word = winner(log, WORDS)
        concrete.append(KEYS[index // 2][WORDS.index(word)] if word else None)
    expected = dict(examples=examples, literal=[literal(row["text"])] * 2, oracle=[row["target"]] * 2,
                    concrete=concrete, fixed=concrete[:2], ordered=[concrete[0], concrete[2]],
                    damaged=[rotate(p) for p in concrete])
    assert expected == row["decisions"], (row["bank"], row["target"], row["wording"], row["item"])
    return expected


def templates(bank, rows, items):
    n = 2 if bank == "pilot" else 8
    by_key = {(r["target"], r["wording"], r["item"]): r["text"] for r in rows}
    assert len(rows) == len(by_key) == len(set(by_key.values())) == 6 * n * len(items)
    if bank == "pilot":
        item = items[0]
        pattern = r"\b" + re.escape(item) + r"\b"
        data = {t: [re.sub(pattern, "{item}", by_key[t, i, item]) for i in range(n)] for t in TARGETS}
        assert sha256(json.dumps(data, sort_keys=True).encode()).hexdigest() == PILOT
    else:
        filename = "memory_paraphrases.json" if bank == "seen" else "memory_novel607.json"
        raw = Path(__file__).with_name(filename).read_bytes()
        if bank == "seen":
            assert sha256(raw).hexdigest() == MAIN
        data = json.loads(raw)
    assert set(data) == set(TARGETS) and all(len(q) == n for q in data.values())
    phrases = {q for group in data.values() for q in group}
    assert len(phrases) == 6 * n and all(q.count("{item}") == 1 for q in phrases)
    assert by_key == {(t, i, x): q.format(item=x) for t in TARGETS
                      for i, q in enumerate(data[t]) for x in items}
    if bank == "fresh":
        no_city = sum(not re.search(r"\bcity\b", q, re.I)
                      for t in TARGETS if t.endswith("-city") for q in data[t])
        assert no_city > 0
        print(no_city, "fresh location templates without the word city.")
    return phrases


def requests(rows, items):
    language, votes, hits = defaultdict(Counter), defaultdict(Counter), Counter()
    for row in rows:
        target = row["target"]
        for arm, choices in decisions(row).items():
            first = choices[0]
            split = any(p != first for p in choices)
            selected = None if split else first
            votes[target, row["item"]][arm, selected] += 1
            hits[arm, target, row["wording"]] += selected == target
            for key in (arm, arm + "-" + target):
                language[key].update(n=1, robust=selected == target, covered=selected is not None,
                                     first=first == target, tie=None in choices, disagree=split)
    for (arm, target, _), count in hits.items():
        for key in (arm, arm + "-" + target):
            language[key].update(templates=1, perfect=count == len(items))
    for c in language.values():
        c["wrong"] = c["covered"] - c["robust"]
    return language, votes, hits


def intervals(hits, n):
    # Sample whole wordings within each target. Keep all item pairs together.
    k = len({i for _, _, i in hits})
    result = {}
    for arm in ("examples", "literal"):
        differences = [[hits["concrete", t, i] - hits[arm, t, i] for i in range(k)] for t in TARGETS]
        rng = Random(6070)
        draws = sorted(sum(row[int(k * rng.random())] for row in differences for _ in range(k))
                       for _ in range(5000))
        result[arm] = [sum(map(sum, differences)) / n, draws[124] / n, draws[4875] / n]
    return result


def executions(index, reference, votes):
    # Weight each distinct path by the number of wordings that chose it.
    cells = defaultdict(Counter)
    empty = dict(answer=None, status="uncertain", steps=[], visits=0)
    for (key, target), truth in reference.items():
        _, item, condition = key
        for (arm, selected), count in votes[target, item].items():
            path = empty if selected is None else index[key]["paths"][selected]
            response = "answer" if condition == "valid" else "status"
            answered = path[response] == truth[response]
            strict = selected == target and path == truth
            cells[arm + "-" + condition].update(
                n=count, strict=count * strict, answered=count * answered,
                lucky=count * (answered and not strict), abstain=count * (path["answer"] is None),
                wrong_program=count * (selected != target), record_error=count * (selected == target and not strict),
                calls=count * len(path["steps"]), visits=count * path["visits"])
    return cells


def corruptions(row, journal, paths):
    # Mutate in memory only. Even if all four votes tied, force a different decision.
    log = row["model"]["concrete"][0]
    trials = [(log, "scores", [0] * 6 if log["word"] else [1, 0, 0, 0, 0, 0]),
              (log, "raw", next(w for w in WORDS if w != log["word"])),
              (row["model"], "concrete", row["model"]["concrete"][:3])]
    for arm, values in row["decisions"].items():
        trials.append((row["decisions"], arm, [None if values[0] else TARGETS[0], *values[1:]]))
    path = paths[0]["paths"]["middle-city"]
    damages = [(paths[0], "at", 0), (path, "proof", []), (path, "answer", "wrong"), (path, "visits", -1)]
    for changes, check in ((trials, lambda: decisions(row)), (damages, lambda: histories(journal, paths))):
        for obj, key, wrong in changes:
            old, obj[key] = obj[key], wrong
            try:
                check()
            except AssertionError:
                pass
            else:
                raise ValueError("Accepted changed " + key)
            finally:
                obj[key] = old
    return len(trials) + len(damages)


def audit(src, out, names):
    source = src / "journal.jsonl"
    assert sha256(source.read_bytes()).hexdigest() == JOURNALS[src.name]
    journal, paths = lines(source), lines(out / "paths.jsonl")
    index, reference = histories(journal, paths)
    items = sorted({item for _, item, _ in index})
    assert len(items) == (13 if src.name == "pilot" else 16)
    rows = lines(out / "rows.jsonl")
    scores = json.loads((out / "scores.json").read_text())
    assert set(scores) == set(names) == {r["bank"] for r in rows}
    banks = {}
    for bank in names:
        subset = [r for r in rows if r["bank"] == bank]
        banks[bank] = templates(bank, subset, items)
        language, votes, hits = requests(subset, items)
        assert language == scores[bank]["language"], (bank, "language")
        assert executions(index, reference, votes) == scores[bank]["cells"], (bank, "paths")
        assert intervals(hits, len(subset)) == scores[bank]["delta"], (bank, "intervals")
        print(bank, len(subset), "questions, decisions, scores and paired intervals matched.")
    count = corruptions(rows[0], journal, paths)
    print(src.name, 6 * len(paths), "paths verified.", count, "corruptions rejected.")
    return banks


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run with assertions enabled")
    source, output = map(Path, sys.argv[1:])
    pilot = audit(source / "pilot", output / "pilot", ("pilot",))["pilot"]
    main = audit(source / "run", output / "run", ("seen", "fresh"))
    print("Fresh template overlap with pilot", len(pilot & main["fresh"]),
          "and seen", len(main["seen"] & main["fresh"]))
