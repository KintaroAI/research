"""F594. Recount saved predictions, word selections and local searches on CPU."""
from collections import Counter
import json
import math
from pathlib import Path
import sys

from memory_audit import PATTERNS, check, relation, verify_scene
from memory_boxes import rows as panel


ROLES = ("left", "right")
FORMS = {"590": ("base", "verb_ab", "direct_ab"), "594": ("fresh",)}
TEMPLATES = {
    "base": ("The {1} is in the {0} box.", "The {0} box is with {1}."),
    "verb_ab": ("The {1} lies in the {0} box.", "The {0} box belongs to {1}."),
    "direct_ab": ("The {0} box holds the {1}.", "{1} has the {0} box."),
    "fresh": ("The {1} sits in the {0} box.", "The {0} box went to {1}."),
}


def facts(text, role):
    """Ordered (color, object or owner) pairs from the original English."""
    i = ROLES.index(role)
    return tuple(relation(text, PATTERNS["inverse"][i], "c", ("o", "n")[i]).items())


def render(pairs, role, form):
    template = TEMPLATES[form][ROLES.index(role)]
    return " ".join(template.format(*p) for p in pairs)


def selections(rows, evidence, report, form):
    traces = {(r["role"], r["source"]): r["clauses"] for r in evidence}
    check(len(traces) == len(evidence), "duplicate trace")
    for role in ROLES:
        scores = report[role]
        hits, reverse, confidence = [0, 0], [0, 0], [0., 0.]
        for source, count in Counter(r[role] for r in rows).items():
            pairs = facts(source, role)
            text = render(pairs, role, form)
            clauses = traces.pop((role, text))
            for clause, target, sentence in zip(clauses, pairs, text[:-1].split("."), strict=True):
                words = sentence.split()
                check(clause["words"] == words and len(clause["p"]) == 2, text)
                for i, p in enumerate(clause["p"]):
                    check(len(p) == len(words) and all(0 <= x <= 1 for x in p)
                          and abs(math.fsum(p) - 1) < 1e-6, "invalid attention")
                    # Like torch.argmax, take the first exact maximum. Weight by visits.
                    winner = words[p.index(max(p))]
                    hits[i] += count * (winner == target[i])
                    reverse[i] += count * (winner == target[1-i])
                    confidence[i] += count * max(p)
        n = 2 * len(rows)
        check(n == scores["n"] and hits == scores["hits"], (form, role, hits))
        for name, values in (("expected", hits), ("reversed", reverse), ("confidence", confidence)):
            for total, rate in zip(values, scores[name], strict=True):
                check(abs(total/n - rate) < 1e-6, (form, role, name))
    check(not traces, "unexpected evidence")


def recount(rows, tag, scores):
    ok, free, positions = [], 0, 0
    for r in rows:
        item, k = r["arms"][tag], r["gold"]
        a, b = item["logits"]
        check(math.isfinite(a) and math.isfinite(b) and item["positions"] > 0, tag)
        ok.append(a > b if k == 0 else b > a)
        answer = " " + r["objects"][k] if tag.startswith("reverse.") else r["names"][k]
        free += item["top"] == answer
        positions += item["positions"]
    whole = [all(ok[i:i+8]) for i in range(0, len(ok), 8)]
    expected = dict(rows=sum(ok), groups=sum(whole), n=len(whole), unrestricted=free,
                    positions=positions/len(ok),
                    quarters=sum(all(ok[i:i+4]) for i in range(0, len(ok), 4)),
                    both_a=sum(v and ok[i ^ 2] for i, v in enumerate(ok) if not i & 2),
                    both_b=sum(v and ok[i ^ 1] for i, v in enumerate(ok) if not i & 1))
    for key, value in expected.items():
        check(scores[key] == value, (tag, key, value))
    wins, n, z = sum(whole), len(whole), 1.95996398454
    radius = z * math.sqrt(wins*(n-wins)/n + z*z/4)
    for bound, sign in zip(scores["interval"], (-1, 1), strict=True):
        check(abs(bound - (wins + z*z/2 + sign*radius)/(n + z*z)) < 1e-12, (tag, "Wilson"))
    for same, name in ((True, "same"), (False, "opposite")):
        ids = [i for i, r in enumerate(rows[::8]) if (r["order_a"] == r["order_b"]) == same]
        counts = [sum(sum(ok[8*i:8*i+8]) for i in ids), 8*len(ids), sum(whole[i] for i in ids), len(ids)]
        check(scores["order"][name] == counts, (tag, name))
    return whole


def paired(a, b, interval):
    # Recount the paired point estimate. Exact bootstrap draws are checked by replay.
    gains = [x-y for x, y in zip(a, b, strict=True)]
    point, lo, hi = interval
    check(point == sum(gains)/len(gains) and min(gains) <= lo <= point <= hi <= max(gains),
          "paired scene difference")


def answers(rows, seed, results, reference):
    check(len(rows) == 1024, "panel size")
    forms = FORMS[seed]
    questions = forms + (("reverse",) if seed == "590" else ())
    check(set(reference) == {*questions, "compact"}, "reference coverage")
    tags = {k+".text": s for k, s in reference.items()}
    for form in questions:
        for mode in ("soft", "hard") + (ROLES if form == "verb_ab" else ()):
            tags[form+"."+mode] = results[form][mode]
    for i in range(0, len(rows), 8):
        verify_scene(rows[i:i+8])
    for i, (r, original) in enumerate(zip(rows, panel("test", "inverse", seed=int(seed)), strict=True)):
        check(r == dict(original, arms=r["arms"]) and r["arms"].keys() == tags.keys(), (seed, i))
        if seed == "590":
            # Follow the owner backwards through English, independent of the forward question.
            color = dict((v, k) for k, v in facts(r["right"], "right"))[r["names"][r["q"]]]
            check(dict(facts(r["left"], "left"))[color] == r["objects"][r["gold"]], "reverse")
            for role, bit in (("left", 2), ("right", 1)):
                check(r["arms"]["verb_ab."+role] == rows[i & ~bit]["arms"]["verb_ab.soft"],
                      ("held record", role, i))
    wins = {tag: recount(rows, tag, scores) for tag, scores in tags.items()}
    for form in forms:
        for mode in ("soft", "hard"):
            paired(wins[form+"."+mode], wins[form+".text"], results[form][mode]["vs_text"])
    if seed == "590":
        for role in ROLES:
            s = results["verb_ab"][role]
            check(s["rows"] <= 512 and s["groups"] == s["quarters"] == 0, "erasure ceiling")
            paired(wins["verb_ab.soft"], wins["verb_ab."+role], s["gain"])
    return [{tag: r["arms"][tag] for tag in tags if tag.endswith(".text")} for r in rows]


def search(rows, records, scores):
    lookup = {(r["role"], r["objective"], r["source"]): r for r in records}
    check(len(lookup) == len(records), "duplicate lookup")
    for role in ROLES:
        sources = {r[role] for r in rows}
        for task in ("paraphrase", "reorder", "verbs", "verbs_reorder"):
            form = {"paraphrase": "direct_ab", "reorder": "base"}.get(task, "verb_ab")
            report = scores[role][task]
            group = {}
            for source in sources:
                r = lookup.pop((role, task, source))
                pairs = facts(source, role)
                if task.endswith("reorder"):
                    pairs = pairs[::-1]
                (c, x), (d, y) = pairs
                choices = render(pairs, role, form), render(((c, y), (d, x)), role, form)
                check(choices == (r["same"], r["swapped"]), "candidate binding")
                group[choices] = r
                for k in ("same", "swapped"):
                    check(r["best"][k] == max(r["fixed"][k], r["best"]["reversed_"+k]), "maximum")
            check(len(group) == report["n"] == len(sources), "lookup coverage")
            for method in ("fixed", "best", "product"):
                gaps = {}
                for key, r in group.items():
                    s = r[method]
                    gaps[key] = g = s["same"] - s["swapped"]
                    check(math.isfinite(g) and g == s["gap"], "gap")
                values = gaps.values()
                pairs = [(g, gaps[b, a]) for (a, b), g in gaps.items() if a < b]
                check(2*len(pairs) == len(group), "missing assignment")
                expected = dict(correct=sum(x > 0 for x in values), ties=sum(x == 0 for x in values),
                                near_nonzero=sum(0 < abs(x) <= 1e-6 for x in values),
                                paired=sum(x > 0 and y > 0 for x, y in pairs), pairs=len(pairs),
                                mean_gap=math.fsum(values)/len(group))
                check(report[method] == expected, (role, task, method))
    check(not lookup, "unexpected lookup")


def verify(out):
    reference = json.loads((out/"reference.json").read_text())
    controls = {}
    for arm in ("teacher", "label", "lexical"):
        def load(name):
            return json.loads((out/arm/(name+".json")).read_text())
        results, evidence = load("results"), load("attention")
        for seed, forms in FORMS.items():
            rows = load("rows-"+seed)
            text = answers(rows, seed, results[seed], reference[seed])
            check(controls.setdefault(seed, text) == text, "unmatched reader controls")
            for form in forms:
                selections(rows, evidence[seed][form], results[seed][form]["roles"], form)
            if seed == "590":
                search(rows, load("lookup"), results["search"])
        print("PASS", arm, "answers, held records, reverse, roles, paired search. Seed 594 diagnostic.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
