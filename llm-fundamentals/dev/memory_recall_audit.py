"""CPU audit of F598 from chronological English records and saved first-token logits."""
from collections import defaultdict
import json
from pathlib import Path
import sys

from memory_audit import check, verify_scene
from memory_covariance_audit import NEW
from memory_objective_audit import facts, paired, recount, render

REFS = {"supplied", "literal", "peak", "discrete", "common96", "latest", "bag"}
ARMS = REFS | {"full", "hold_a", "hold_b"}
COMPARISONS = REFS - {"peak"}


def timeline(sources, rows, n):
    """Rebuild latest versions by meaning and by bag, without stored selector keys."""
    check(len(rows) == n*8 and len(sources) == n*256, "stream coverage")
    blocks = defaultdict(list)
    for i, r in enumerate(rows):
        check((r["scene"], r["q"], r["a"], r["b"]) == (i//8, i//4%2, i//2%2, i%2), i)
        check(r["refs"].keys() == REFS and r["arms"].keys() == ARMS, ("arms", i))
        for tag, bit in (("hold_a", 2), ("hold_b", 1)):
            check(r["arms"][tag] == rows[i & ~bit]["arms"]["supplied"], (tag, i))
        blocks[r["cutoff"]].append(r)
    for i in range(0, len(rows), 8):
        group = rows[i:i+8]
        verify_scene([dict(r, left=r["left"].replace(" lies in ", " is in ")) for r in group])
        check({r["visit"] for r in group} == {0, 1}, "two visits")
        for j, r in enumerate(group[:4]):
            check(r["refs"] == group[j+4]["refs"], "question leakage")
    check(set(blocks) == set(range(127, len(sources), 128)), "missing block")
    last, bags = {}, {}
    for t, (left, right) in enumerate(sources):
        a, b = facts(left, "left"), facts(right, "right")
        check(dict(a).keys() == dict(b).keys(), ("color mismatch", t))
        last[frozenset(a)] = t
        bags[frozenset(w for pair in a for w in pair)] = t
        if t not in blocks:
            continue
        items = blocks[t]
        check(len(items) == 4 and len({r["scene"] for r in items}) == 1, ("visit size", t))
        check(len({r["a"] ^ r["b"] for r in items}) == 1, ("visit mapping", t))
        for r in items:
            check(r["visit"] == int(t >= n*128), ("visit order", t))
            refs = r["refs"]
            check(all(x is None or (type(x) is int and 0 <= x <= t) for x in refs.values()),
                  ("future reference", t))
            cue = facts(r["left"].replace(" lies in ", " is in "), "left")
            stamp = last[frozenset(cue)]
            check(32 <= t-stamp < 128 and stamp == r["truth"] == refs["literal"] == refs["supplied"],
                  ("latest binding", t))
            check(bags[frozenset(w for pair in cue for w in pair)] == refs["bag"] and
                  refs["latest"] == t and refs["peak"] == refs["discrete"], ("address control", t))
            old, owner = sources[stamp]
            check(render(facts(old, "left")[::-1], "left", "verb_ab") == r["left"] and
                  r["right"] == owner, ("changed cue", stamp))
            colors = r["colors"]
            check([c for c, _ in cue] == colors[::1-2*r["order_a"]] and
                  [c for c, _ in facts(owner, "right")] == colors[::1-2*r["order_b"]], "clause order")
            color = {word: c for c, word in cue}[r["query"]]
            check(dict(facts(owner, "right"))[color] == r["names"][r["gold"]], "owner")
            check(not set(r["names"]).intersection(r["left"].replace(".", "").split()), "leakage")


def audit(sources, rows, result, n=128):
    timeline(sources, rows, n)
    scores = result["scores"]
    check(scores.keys() == ARMS and result["gain"].keys() == COMPARISONS, "report arms")
    whole = {arm: recount(rows, arm, scores[arm]) for arm in ARMS}
    for arm in REFS:
        found = right = 0
        strict = []
        for r in rows:
            t = r["refs"][arm]
            found += t is not None
            right += t == r["truth"]
            logits, k = r["arms"][arm]["logits"], r["gold"]
            strict.append(t == r["truth"] and logits[k] > logits[1-k])
        groups = sum(all(strict[i:i+8]) for i in range(0, len(strict), 8))
        check(scores[arm]["delivered"] == [found, right, sum(strict), groups], ("delivered", arm))
    for arm in COMPARISONS:
        paired(whole["peak"], whole[arm], result["gain"][arm])
    check(not any(whole["hold_a"] + whole["hold_b"]), "held input solved a group")


def verify(out):
    def read(name):
        return json.loads((out/(name+".json")).read_text())
    result = read("results")
    familiar = read("known-rows")
    for tag in ("known", "new"):
        rows = familiar if tag == "known" else read(tag+"-rows")
        if tag == "new":
            for r, ref in zip(rows, familiar, strict=True):
                for k in ("objects", "names", "colors"):
                    check(r[k] == [NEW[w] for w in ref[k]], ("replacement", k))
        audit(read(tag+"-sources"), rows, result[tag])
        print("PASS", tag, "latest bindings, times, switched facts, ten arms and paired gains")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
