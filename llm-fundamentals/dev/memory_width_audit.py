"""F600. Rebuild panel labels, two-step decisions and paired gains on CPU.

Use saved word choices, probabilities and teacher tokens as observations.
The independent model replay checks how the writer and reader produced them.
"""
import json
import math
from pathlib import Path
import sys

import numpy as np

from memory_audit import check
import memory_boxes as boxes
from memory_covariance_audit import NEW
from memory_fetch import digest


WIDTHS = (2, 3, 4, 8)
SHUFFLES = ("shuffle599", "shuffle600", "shuffle601")
FITS = ("zero", "positive", "negative", "initial_zero", "initial_positive", "initial_negative",
        "reverse", *SHUFFLES)
SOFT = ("soft_zero", "soft_positive", "shifted")
MAPPED = {"zero", "positive", "soft_positive", "shifted", "initial_positive", "reverse"}
ARMS = {*FITS, *SOFT, "teacher", "fixed", "position"}
BASELINES = {"zero", "initial_positive", "shuffled", "teacher", "fixed", "soft_positive"}
NAMES = set(boxes.PEOPLE) | {NEW[w] for w in boxes.PEOPLE}


def read(out, name):
    return json.loads((out / (name + ".json")).read_text())


def setup(out):
    prior = out.parents[1] / "exp_00599/001_repair"
    pilot = read(out, "preflight")
    check(pilot["sources"] == {name: digest(prior / (name + ".json")) for name in ("fit", "labels")},
          "F599 inputs")
    spec = Path(__file__).resolve().parents[1] / "tasks/00588-memory-width.json"
    check(pilot["spec_sha256"] == digest(spec), "setup changed")
    for tag, limit in (("known", .98), ("new", .90)):
        for k in WIDTHS:
            s = pilot["results"][tag][str(k)]
            check(s["reference"] == s["n"] == 16*4*k and s["position"] == 0 and
                  limit <= s["roles"] <= 1 and .95 <= s["oracle"]/s["n"] <= 1, ("pilot", tag, k))
    w = read(out, "coefficients")
    check(w.keys() == set(FITS) and all(len(x) == 6 and all(map(math.isfinite, x))
                                        for x in w.values()), "coefficients")
    for arm, value in (("zero", 0), ("positive", .1), ("negative", -.1)):
        check(w["initial_"+arm] == [value]*6, ("start", arm))
    check(w["zero"] == read(prior, "fit")["coefficients"]["student"]["values"] and
          w["reverse"] == [-v for v in w["zero"]], "binary fit and sign reversal")
    return w


def controls(row):
    """Read only the selected words. Reject ambiguous object and color matches."""
    x, y = row["x"], row["y"]
    items = [word for _, word in x]
    colors = [color for color, _ in y]
    fixed = position = None
    if items.count(row["query"]) == 1:
        i = items.index(row["query"])
        position = y[i][1]
        if colors.count(x[i][0]) == 1:
            fixed = y[colors.index(x[i][0])][1]
    return fixed, position


def sources(rows, tag, k, report):
    """Recover the two assignments by rotating word lists, then join by color."""
    translate = NEW.__getitem__ if tag == "new" else str
    fields = {"objects": boxes.OBJECTS, "names": boxes.PEOPLE, "colors": boxes.COLORS}
    allowed = {f: set(map(translate, vocab)) for f, vocab in fields.items()}
    held = {f: {frozenset(map(translate, v)) for v in boxes.partition(fields[f], "test")}
            for f in ("objects", "names")}
    signatures, picked, decoded = set(), {}, {}
    goals = []
    hits = ceiling = 0
    check(len(rows) == 128*4*k, "panel count")
    for i, row in enumerate(rows):
        panel, a, b, q = (row[f] for f in ("panel", "a", "b", "q"))
        check((panel, a, b, q) == (i//(4*k), i//(2*k)%2, i//k%2, i%k), ("factorial cell", i))
        if i % (4*k) == 0:
            base = {f: row[f] for f in (*fields, "order_a", "order_b")}
            for f, vocab in allowed.items():
                words = frozenset(base[f])
                check(k == len(base[f]) == len(words) and words <= vocab, ("vocabulary", panel, f))
                if k == 2 and f in held:
                    check(words in held[f], ("held-out pair", panel, f))
            signature = tuple(frozenset(base[f]) for f in fields)
            check(signature not in signatures, ("duplicate panel", panel))
            signatures.add(signature)
            left, right = base["order_a"], base["order_b"]
            check(sorted(left) == sorted(right) == list(range(k)) and
                  all(x != y for x, y in zip(left, right)), ("derangement", panel))
        check(all(row[f] == value for f, value in base.items()), ("changed panel", i))
        check(row["query"] == base["objects"][q] and row["arms"].keys() == ARMS, ("query", i))
        colors, objects, names = base["colors"], base["objects"], base["names"]
        items = objects[a:] + objects[:a]
        owners = names[b:] + names[:b]
        x = [(colors[j], items[j]) for j in left]
        y = [(colors[j], owners[j]) for j in right]
        first = [obj for _, obj in x].index(row["query"])
        second = [color for color, _ in y].index(x[first][0])
        gold = y[second][1]
        check(y[first][1] != gold, ("same position shortcut", i))
        goals.append((first, second, gold))
        for key, pairs, common in (("x", x, "The lies in the box"), ("y", y, "The box is with")):
            for target, actual in zip(pairs, row[key], strict=True):
                check(len(actual) == 2 and set(actual) <= {*common.split(), *target} and
                      picked.setdefault((key, target), actual) == actual, ("clause selection", key, i))
                hits += sum(u == v for u, v in zip(target, actual))
        arms = row["arms"]
        check(controls(row) == (arms["fixed"]["answer"], arms["position"]["answer"]), ("controls", i))
        # F598's fixed prompt takes 21 positions. Each A and B clause adds four.
        check(isinstance(arms["teacher"]["answer"], str) and arms["teacher"]["positions"] == 21+8*k,
              ("teacher prompt", i))
        hard = [name for _, name in row["y"]]
        soft = arms["soft_positive"]["words"]
        check(len(soft) == k and set(soft) <= NAMES and decoded.setdefault(tuple(y), soft) == soft,
              ("name dictionary", i))
        ceiling += soft[second] == gold
        check(all(arms[key]["words"] == hard for key in FITS) and
              all(arms[key]["words"] == soft for key in SOFT), ("output vocabulary", i))
    stats = dict(roles=hits/(len(rows)*4*k), oracle=ceiling, n=len(rows), reference=len(rows), position=0)
    check(all(report[key] == v for key, v in stats.items()), ("writer and oracle", stats))
    return tuple(map(np.asarray, zip(*goals)))


def decisions(arms, k, first, second, arm):
    """All K questions together expose the entire matrix of conditional probabilities."""
    data = [r[arm] for r in arms]
    p, r, y = [np.asarray([d[key] for d in data], dtype=float) for key in ("p", "r", "y")]
    stats, picks = {}, {}
    for field, probs, truth in (("first", p, first), ("second", r, second), ("final", y, second)):
        check(probs.shape == (len(data), k) and (probs > 0).all() and
              np.allclose(probs.sum(1), 1, atol=1e-6, rtol=0), ("probabilities", arm, field))
        maxima = probs == probs.max(1, keepdims=True)
        tied = maxima.sum(1) > 1
        picks[field] = np.where(tied, -1, probs.argmax(1))
        stats[field] = int((picks[field] == truth).sum())
        stats[field+"_ties"] = int(tied.sum())
    # The true first index permutes the queries into A clause order.
    order = first.reshape(-1, k).argsort(1)
    transitions = np.take_along_axis(r.reshape(-1, k, k), order[:, :, None], axis=1)
    if arm in MAPPED:
        for i, d in enumerate(data[:8*4*k]):
            check(np.array_equal(d["attention"], transitions[i//k]), ("attention map", arm, i))
    marginal = p.reshape(-1, k, k) @ transitions
    check(np.allclose(marginal.reshape(-1, k), y, atol=1e-6, rtol=0), ("B marginal", arm))
    by_b = p.reshape(-1, 2, k, k)
    check(np.allclose(by_b[:, 0], by_b[:, 1], atol=1e-6, rtol=0), ("B influenced first hop", arm))
    others = y.copy()
    index = np.arange(len(y)), second
    others[index] = -np.inf
    stats["margin"] = float((y[index] - others.max(1)).mean())
    for i, (d, j) in enumerate(zip(data, picks["final"], strict=True)):
        check(d["answer"] == (None if j == -1 else d["words"][j]), ("decoded answer", arm, i))
    return stats, p, r


def features(weights, traces):
    """All hard arms share features. Centered log probabilities remove softmax offsets."""
    for stage, cols in enumerate((slice(0, 2), slice(2, 6))):
        w = np.array([weights[key][cols] for key in FITS])
        logs = np.log([traces[key][stage] for key in FITS])
        z = (logs - logs.mean(2, keepdims=True)).reshape(len(FITS), -1)
        # Project onto the column space of the reported weights. A shared input
        # must explain all ten fits simultaneously, including both sign flips.
        check(np.max(np.abs(z - (w @ np.linalg.pinv(w)) @ z)) < 2e-5, ("shared scores", stage))
    for soft, hard in (("soft_zero", "zero"), ("soft_positive", "positive"), ("shifted", "positive")):
        check(np.allclose(traces[soft][0], traces[hard][0], atol=1e-6, rtol=0), ("soft first hop", soft))


def audit(rows, tag, k, report, weights):
    first, second, gold = sources(rows, tag, k, report)
    arms = [row["arms"] for row in rows]
    check(report["scores"].keys() == ARMS and report["gains"].keys() == BASELINES, "reported methods")
    rates, traces = {}, {}
    for arm in ARMS:
        hits = np.array([r[arm]["answer"] for r in arms], dtype=object) == gold
        panels = hits.reshape(128, 4*k)
        rates[arm] = panels.mean(1)
        stats = dict(n=len(rows), answers=int(hits.sum()), groups=int(panels.all(1).sum()))
        if arm in FITS or arm in SOFT:
            extra, p, r = decisions(arms, k, first, second, arm)
            traces[arm] = p, r
            stats.update(extra)
        saved = report["scores"][arm]
        check(stats.keys() == saved.keys() and all(abs(saved[t]-v) < 1e-12 for t, v in stats.items()),
              ("scores", arm, stats))
    features(weights, traces)
    rates["shuffled"] = sum(rates[arm] for arm in SHUFFLES)/3
    draws = np.random.default_rng(6000).integers(128, size=(5000, 128))
    for method, gain in report["gains"].items():
        delta = rates["positive"] - rates[method]
        bounds = np.percentile(delta[draws].mean(1), (2.5, 97.5))
        check(len(gain) == 3 and np.allclose(gain, [delta.mean(), *bounds], atol=1e-12, rtol=0),
              ("paired bootstrap", method))


def verify(out):
    weights = setup(out)
    results = read(out, "results")
    check(results.keys() == {"known", "new"}, "vocabularies")
    for tag, cells in results.items():
        check(cells.keys() == set(map(str, WIDTHS)), "widths")
        for key, report in cells.items():
            audit(read(out, f"{tag}-{key}"), tag, int(key), report, weights)
            print("PASS", tag, key, "panels, slots, controls, marginals, scores and paired gains")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
