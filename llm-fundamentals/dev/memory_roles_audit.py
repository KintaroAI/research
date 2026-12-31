"""F602. Parse the archived transfers, recount both roles and resample whole panels."""
from itertools import product
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

from memory_audit import check
import memory_boxes as boxes
from memory_covariance_audit import NEW


ARMS = {"exact", "position", "mean", "canonical", "slot", "record", "soft", "direct", "reuse"}
BASELINES = {"direct", "mean", "slot", "soft"}
NAMES = set(boxes.PEOPLE) | {NEW[name] for name in boxes.PEOPLE} | {""}  # Ties abstain.
PATTERNS = (
    r"(\w+) gave the (\w+) box to (\w+)\.",
    r"(\w+) received the (\w+) box from (\w+)\.",
)


def read(out, key):
    return json.loads((out / (key + ".json")).read_text())


def facts(rows, tag, n):
    translate = NEW.__getitem__ if tag == "new" else str
    colors, objects = (set(map(translate, words)) for words in (boxes.COLORS, boxes.OBJECTS))
    split = "pilot" if n == 16 else "test"
    pairs = {frozenset(map(translate, p)) for p in boxes.partition(boxes.PEOPLE, split)}
    check(len(rows) == 4*n, "number of transfers")
    panels = [{} for _ in range(n)]
    for row in rows:
        panel, order, verb = (row[key] for key in ("panel", "order", "verb"))
        check(type(panel) is int and 0 <= panel < n and type(order) is type(verb) is int and
              order in (0, 1) and verb in (0, 1), "invalid panel coordinates")
        check((order, verb) not in panels[panel], ("duplicate transfer", panel))
        panels[panel][order, verb] = row

    canonical, writes, signatures = {}, {}, set()
    outcomes = {arm: np.zeros((n, 2, 2, 2), dtype=bool) for arm in ARMS}
    for panel, group in enumerate(panels):
        check(len(group) == 4, ("missing transfer", panel))
        base = group[0, 0]
        pair = [base["x"], base["y"]]
        color, item = base["color"], base["item"]
        check(frozenset(pair) in pairs and color in colors and item in objects, ("vocabulary", panel))
        signature = frozenset(pair), color, item
        check(signature not in signatures, ("duplicate panel", panel))
        signatures.add(signature)
        for order, verb in product(range(2), repeat=2):
            row = group[order, verb]
            where = panel, order, verb
            match = re.fullmatch(PATTERNS[verb], row["event"])
            check(match and item not in row["event"].split(), ("event", where))
            x, shade, y = match.groups()
            check([x, y] == [row["x"], row["y"]] == (pair[::-1] if order else pair) and
                  shade == color == row["color"] and item == row["item"], ("changed facts", where))
            gold = [x, y] if not verb else [y, x]
            arms = row["arms"]
            check(arms.keys() == ARMS, ("arms", where))
            for arm, answers in arms.items():
                check(isinstance(answers, list) and len(answers) == 2 and all(isinstance(v, str) for v in answers),
                      ("role decisions", where, arm))
                outcomes[arm][where] = [a == g for a, g in zip(answers, gold)]
            check(arms["exact"] == gold and arms["position"] == [x, y], ("controls", where))
            check(arms["reuse"] == [arms["record"][1]]*2, ("after-only reuse", where))
            # Some identical events are later associated with different objects.
            written = [arms[k] for k in ("record", "soft", "mean", "slot")]
            check(writes.setdefault(row["event"], written) == written, ("changed write", where))
            for arm in ("mean", "slot", "canonical", "soft"):
                check(set(arms[arm]) <= NAMES and (arm == "soft" or arms[arm][0] == arms[arm][1]),
                      ("dictionary or pooled readout", arm, where))
            key = tuple(sorted(row["event"].rstrip(".").split()))
            check(canonical.setdefault(key, arms["canonical"]) == arms["canonical"], ("bag identity", where))
    return outcomes


def audit(rows, tag, report, n=128):
    outcomes = facts(rows, tag, n)
    check(report["scores"].keys() == ARMS and report["gains"].keys() == BASELINES, "reported arms")
    complete = {}
    for arm, hits in outcomes.items():
        complete[arm] = hits.all(axis=(1, 2, 3)).astype(float)
        counts = dict(rows=int(hits.sum()), complete=int(complete[arm].sum()),
                      by_verb=hits.sum(axis=(0, 1, 3)).tolist(), by_role=hits.sum(axis=(0, 1, 2)).tolist())
        check(counts == report["scores"][arm], ("counts", arm, counts))
    for arm in ("position", "canonical", "mean", "slot", "reuse"):
        check(not complete[arm].any() and outcomes[arm].sum() <= 4*n, ("shortcut", arm))
    before, after, direct_before, direct_after = report["lengths"]
    check(0 < before == after < direct_before == direct_after, "prompt lengths")
    # Vector deltas require a model replay. Here bound their possible counts.
    check(report["changes"].keys() == {"mean", "first", "second"}, "pooling diagnostics")
    for name, values in report["changes"].items():
        maximum = values["maximum"]
        check(math.isfinite(maximum) and maximum >= 0 and
              0 <= values["changed_bf16"] <= values["changed"] <= 2*n and
              (maximum > 0) == (values["changed"] > 0), ("order changes", name))
    draws = np.random.default_rng(6020).integers(n, size=(5000, n))
    for arm, saved in report["gains"].items():
        delta = complete["record"] - complete[arm]
        bounds = np.percentile(delta[draws].mean(1), (2.5, 97.5))
        check(len(saved) == 3 and np.allclose(saved, [delta.mean(), *bounds], atol=1e-12, rtol=0),
              ("panel bootstrap", arm))


def verify(out):
    pilot = read(out, "preflight")["results"]
    for results, prefix, n in ((pilot, "pilot-", 16), (read(out, "results"), "", 128)):
        check(results.keys() == {"known", "new"}, "vocabularies")
        for tag, cell in results.items():
            audit(read(out, prefix+tag), tag, cell, n)
            check(cell["lengths"] == pilot[tag]["lengths"], ("changed prompt size", tag))
            print("PASS", prefix+tag, "transfers, both reversals, role and verb counts, paired gains")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
