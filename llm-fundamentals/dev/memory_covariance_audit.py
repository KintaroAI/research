"""F596. CPU recount of saved answers, word selections and paired local lookups."""
from collections import Counter
import json
import math
from pathlib import Path
import sys

from memory_audit import check, verify_scene
import memory_boxes as boxes
from memory_objective_audit import ROLES, facts, recount, render

FORMS = ("base", "verb_ab", "direct_ab", "unseen")
SEEDS = (596, 597, 598)
METHODS = {kind+str(seed) for kind in ("paired", "shuffled") for seed in SEEDS} | {
    "counts", "uncoupled", "lexical"}
ARMS = METHODS | {"full", "compact"}
TASKS = ("paraphrase", "reorder", "verbs", "verbs_reorder")
NEW = dict(zip(boxes.OBJECTS + boxes.PEOPLE + boxes.COLORS, (
    "rock map phone apple flower cap sword bag fork shirt cookie chair watch letter ticket gift "
    "Sarah David Lisa Jeff Joe James June Eric Susan Adam Mary Paul Andy Chris Dan Alex "
    "purple brown gold silver gray lime cyan cream").split(), strict=True))


def sources(rows, form, original):
    """Check English bindings in the original, then substitute the vocabulary or grammar."""
    target = {k: {} for k in ROLES}
    for r, ref in zip(rows, original, strict=True):
        check(r["arms"].keys() == ARMS, "arm coverage")
        for k in ("scene", "a", "b", "q", "order_a", "order_b", "gold"):
            check(r[k] == ref[k], k)
        translate = NEW.__getitem__ if form == "unseen" else str
        for k in ("objects", "names", "colors"):
            check(r[k] == list(map(translate, ref[k])), (form, k))
        check(r["query"] == translate(ref["query"]), "query")
        for role in ROLES:
            pairs = [(translate(x), translate(y)) for x, y in facts(ref[role], role)]
            text = render(pairs, role, "base" if form == "unseen" else form)
            check(text == r[role], (form, role, text))
            target[role][text] = pairs
    return target


def selections(rows, targets, report):
    check(report.keys() == set(ROLES), "roles")
    for role in ROLES:
        trace = report[role]
        check(trace["tokens"].keys() == targets[role].keys(), "slot coverage")
        counts = [[0, 0], [0, 0]]
        for text, n in Counter(r[role] for r in rows).items():
            for truth, pair, clause in zip(targets[role][text], trace["tokens"][text],
                                           text[:-1].split(". "), strict=True):
                check(len(pair) == 2 and set(pair) <= set(clause.split()), "slot source")
                for i, token in enumerate(pair):
                    for flip in (0, 1):
                        counts[flip][i] += n * (token == truth[i ^ flip])
        for tag, hits in zip(("expected", "reversed"), counts):
            check(trace[tag] == [v/(2*len(rows)) for v in hits], (role, tag))


def gain(wins, interval):
    difference = [sum(wins["paired"+str(s)][i]-wins["shuffled"+str(s)][i] for s in SEEDS)/3
                  for i in range(len(wins["full"]))]
    point, lo, hi = interval
    check(abs(math.fsum(difference)/len(difference)-point) < 1e-12, "paired seed estimate")
    check(min(difference)-1e-12 <= lo <= point+1e-12 and
          point-1e-12 <= hi <= max(difference)+1e-12, "paired interval")


def search(targets, records, summary):
    lookup = {(r["role"], r["task"], r["source"]): r for r in records}
    check(len(lookup) == len(records), "duplicate lookup")
    check(set(summary) == {r+"."+t for r in ROLES for t in TASKS}, "lookup tasks")
    for role in ROLES:
        for task in TASKS:
            form = {"paraphrase": "direct_ab", "reorder": "base"}.get(task, "verb_ab")
            gaps = {}
            for text, pairs in targets[role].items():
                r = lookup.pop((role, task, text))
                if task.endswith("reorder"):
                    pairs = pairs[::-1]
                (a, x), (b, y) = pairs
                choices = render(pairs, role, form), render(((a, y), (b, x)), role, form)
                check(choices == (r["same"], r["swapped"]), "lookup alternatives")
                p = r["product"]
                g = p["same"] - p["swapped"]
                check(math.isfinite(g) and g == p["gap"], "lookup gap")
                gaps[choices] = g
            pairs = [(v, gaps[b, a]) for (a, b), v in gaps.items() if a < b]
            check(2*len(pairs) == len(gaps) == len(targets[role]), "missing paired assignment")
            values = gaps.values()
            expected = dict(correct=sum(g > 0 for g in values), ties=sum(g == 0 for g in values),
                            near_nonzero=sum(0 < abs(g) <= 1e-6 for g in values),
                            paired=sum(x > 0 and y > 0 for x, y in pairs), pairs=len(pairs),
                            mean_gap=math.fsum(values)/len(gaps))
            check(summary[role+"."+task] == expected, (role, task))
    check(not lookup, "unexpected lookup")


def verify(out):
    def read(key):
        return json.loads((out/(key+".json")).read_text())
    result = read("results")
    original = list(boxes.rows("test", "inverse"))
    for i in range(0, len(original), 8):
        verify_scene(original[i:i+8])
    check(len(set(NEW.values())) == 40 and not set(NEW.values()) & NEW.keys(), "word overlap")
    for form in FORMS:
        rows = read("rows-"+form)
        expected = sources(rows, form, original)
        panel = result["forms"][form]
        check(panel["scores"].keys() == ARMS and result["roles"][form].keys() == METHODS, form)
        gain({k: recount(rows, k, panel["scores"][k]) for k in ARMS}, panel["gain"])
        for method in METHODS:
            selections(rows, expected, result["roles"][form][method])
            if form == "base":
                search(expected, read("search-"+method), result["search"][method])
        print("PASS", form, len(rows), "rows, 11 scores, 9 role traces, paired seed estimate")
    print("PASS nine local search recounts. Exact bootstrap quantiles require scoring replay.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
