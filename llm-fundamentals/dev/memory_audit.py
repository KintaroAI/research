"""Independent CPU recount of the open F590 two-record task. No model imports."""
import itertools
import json
import math
from pathlib import Path
import re
import sys


WORDINGS = ("direct", "inverse")
ARMS = ("full", "erase_a", "erase_b", "compact")
PATTERNS = {
    "direct": (r"The (?P<c>\w+) box holds the (?P<o>\w+)",
               r"(?P<n>\w+) has the (?P<c>\w+) box"),
    "inverse": (r"The (?P<o>\w+) is in the (?P<c>\w+) box",
                r"The (?P<c>\w+) box is with (?P<n>\w+)"),
}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def relation(text, pattern, key, value):
    """Read the two sentences in either order, rejecting an incomplete map."""
    facts = {}
    sentences = text.split(". ")
    check(len(sentences) == 2 and text.endswith("."), text)
    for sentence in (sentences[0], sentences[1][:-1]):
        match = re.fullmatch(pattern, sentence)
        check(match is not None, text)
        facts[match[key]] = match[value]
    check(len(facts) == len(set(facts.values())) == 2, text)
    return facts


def verify_scene(rows):
    """Validate all eight records and return answers derived from English."""
    check(len(rows) == 8, "scene size")
    base = rows[0]
    x, y, z = (base[field] for field in ("objects", "colors", "names"))
    for words in (x, y, z):
        check(len(words) == len(set(words)) == 2, "expected distinct pairs")
    left_pattern, right_pattern = PATTERNS[base["wording"]]
    seen, left, right = set(), {}, {}
    gold = []
    for row in rows:
        a, b, q = row["a"], row["b"], row["q"]
        check(all(type(i) is int and i in (0, 1) for i in (a, b, q)), "binary flags")
        seen.add((a, b, q))
        check((row["objects"], row["colors"], row["names"]) == (x, y, z), "changed pairs")
        check(left.setdefault(a, row["left"]) == row["left"], "A depends on B or question")
        check(right.setdefault(b, row["right"]) == row["right"], "B depends on A or question")
        boxes = relation(row["left"], left_pattern, "o", "c")
        people = relation(row["right"], right_pattern, "c", "n")
        check(boxes == dict(zip(x, y[::-1] if a else y)), "A swap")
        check(people == dict(zip(y, z[::-1] if b else z)), "B swap")
        check(row["query"] == x[q], "query")
        answer = z.index(people[boxes[row["query"]]])
        check(row["gold"] == answer, "answer disagrees with English")
        gold.append(answer)
    check(len(seen) == 8, "missing or duplicated factorial cell")
    return gold


def recount(rows, arms=ARMS, wordings=WORDINGS, n=128):
    """Recompute counts for any arms using the same two-record task."""
    scenes = {(w, i): [] for w, i in itertools.product(wordings, range(n))}
    for row in rows:
        key = row["wording"], row["scene"]
        check(type(row["scene"]) is int and key in scenes, f"unknown scene {key}")
        check(set(row["arms"]) == set(arms), f"wrong arms in {key}")
        scenes[key].append(row)
    totals = {w: {arm: dict(rows=0, groups=0, quarters=0, unrestricted=0)
                  for arm in arms} for w in wordings}
    pairs = {}
    for (wording, i), group in scenes.items():
        try:
            answers = verify_scene(group)
            signature = tuple(group[0][k] for k in ("objects", "colors", "names"))
            check(pairs.setdefault(i, signature) == signature, "unmatched wordings")
            for arm, count in totals[wording].items():
                wins = [0, 0]
                for row, answer in zip(group, answers):
                    result = row["arms"][arm]
                    logits = result["logits"]
                    check(len(logits) == 2 and all(math.isfinite(x) for x in logits), "logits")
                    check(type(result["positions"]) is int and result["positions"] > 0, "positions")
                    check(isinstance(result["top"], str), "top token")
                    wins[row["q"]] += logits[answer] > logits[1 - answer]
                    count["unrestricted"] += result["top"] == row["names"][answer]
                count["rows"] += sum(wins)
                count["quarters"] += wins.count(4)
                count["groups"] += sum(wins) == 8
        except (KeyError, ValueError, TypeError) as error:
            raise ValueError(f"{wording} scene {i}: {error}") from error
    for w in wordings:
        for arm in {"erase_a", "erase_b"}.intersection(arms):
            score = totals[w][arm]
            check(score["rows"] <= 4 * n and score["groups"] == score["quarters"] == 0,
                  f"{w} {arm} exceeds missing-evidence ceiling")
    return totals


def audit(out, arms=ARMS, wordings=WORDINGS, n=128):
    with (out / "rows.jsonl").open() as source:
        counts = recount(map(json.loads, source), arms, wordings, n)
    reported = json.loads((out / "results.json").read_text())
    for w in wordings:
        for arm in arms:
            for field, value in counts[w][arm].items():
                check(reported[w][arm][field] == value, f"{w} {arm} {field} expected {value}")
    return counts


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
    print("PASS: English facts, 2,048 factorial rows, four arms, erasures and all answer counts.")


def by_order(records, arm):
    """Exploratory split. Can the reader match colors across opposite clause order?"""
    counts = {}
    for same in [True, False]:
        selected = [r for r in records if (r['order_a'] == r['order_b']) == same]
        successes, scenes = 0, 0
        for i in range(0, len(selected), 8):
            block = selected[i:i+8]
            total = 0
            for r, gold in zip(block, verify_scene(block)):
                score = r['arms'][arm]['logits']
                total += score[gold] > score[1-gold]
            successes += total
            scenes += total == 8
        counts['same' if same else 'opposite'] = [successes, len(selected), scenes, len(selected)//8]
    return counts
