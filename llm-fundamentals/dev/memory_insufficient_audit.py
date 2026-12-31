"""F601. Reconstruct the six interventions and every decision on CPU."""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import quantiles
import sys

from memory_audit import check
import memory_boxes as boxes
from memory_covariance_audit import NEW


KINDS = ("unique", "irrelevant", "missing_a", "multiple_a", "missing_b", "multiple_b")
VALID = set(KINDS[:2])
NAMES = set(boxes.PEOPLE) | {NEW[w] for w in boxes.PEOPLE}
METHODS = {"original", "spaced", "mean"}
ARMS = {"literal", "peaks", "refuse", *METHODS, *(m+"_forced" for m in METHODS)}
REFUSALS = {*KINDS[2:], "abstain"}


def read(out, key):
    return json.loads((out / (key + ".json")).read_text())


def exact(query, left, right):
    colors = [color for color, item in left if item == query]
    if len(colors) != 1:
        return "multiple_a" if colors else "missing_a"
    owners = [owner for color, owner in right if color == colors[0]]
    if len(owners) != 1:
        return "multiple_b" if owners else "missing_b"
    return owners[0]


def facts(rows, tag, n):
    """Require one controlled edit per affected record, preserving all other slots."""
    translate = NEW.__getitem__ if tag == "new" else str
    objects, names, colors = [set(map(translate, v)) for v in (boxes.OBJECTS, boxes.PEOPLE, boxes.COLORS)]
    check(len(rows) == 6*n, "case count")
    selections = {}
    for panel in range(n):
        batch = rows[6*panel:6*panel+6]
        check([r["kind"] for r in batch] == list(KINDS), ("missing variant", panel))
        base = batch[0]
        query = base["query"]
        first, items = zip(*base["x"], strict=True)
        second, owners = zip(*base["y"], strict=True)
        check(set(first) == set(second) <= colors and len(set(first)) == len(first) == len(second) == 6,
              ("box assignments", panel))
        check(all(x != y for x, y in zip(first, second, strict=True)), ("same index", panel))
        check(query in items and len(set(items)) == len(set(owners)) == 6 and
              set(items) <= objects and set(owners) <= names, ("initial words", panel))
        color = first[items.index(query)]
        for r in batch:
            kind = r["kind"]
            check(r["panel"] == panel and r["query"] == query, ("changed query", panel))
            a, x = zip(*r["x"], strict=True)
            y, b = zip(*r["y"], strict=True)
            check(a == first and b == owners and set(x) <= objects and set(y) <= colors,
                  ("changed structure", panel, kind))
            for side, original, current, target in (("a", items, x, query), ("b", second, y, color)):
                changes = [(u, v) for u, v in zip(original, current, strict=True) if u != v]
                reason = ("edit", panel, kind, side)
                if kind == "irrelevant":
                    check(len(changes) == 1 and target not in changes[0] and changes[0][1] in original, reason)
                elif kind == "missing_"+side:
                    check(len(changes) == 1 and changes[0][0] == target and changes[0][1] not in original, reason)
                elif kind == "multiple_"+side:
                    check(len(changes) == 1 and changes[0][1] == target, reason)
                else:
                    check(not changes, reason)
            gold = exact(query, r["x"], r["y"])
            check(gold == r["gold"] == (base["gold"] if kind in VALID else kind), ("gold", panel, kind))
            for key, actual, common in (("x", "u", "The lies in the box"), ("y", "v", "The box is with")):
                for pair, slots in zip(r[key], r[actual], strict=True):
                    check(len(slots) == 2 and set(slots) <= {*pair, *common.split()} and
                          selections.setdefault((key, *pair), slots) == slots, ("selected slots", panel, key))


def decisions(rows, thresholds):
    check(thresholds.keys() == METHODS, "threshold arms")
    links, decoded = {}, {}
    for r in rows:
        check(r["raw"].keys() == METHODS, "score methods")
        answers = dict(literal=r["gold"], peaks=exact(r["query"], r["u"], r["v"]), refuse="abstain")
        for method, raw in r["raw"].items():
            names = raw["names"]
            check(len(names) == 6 and set(names) <= NAMES, ("decoded names", method))
            for pair, name in zip(r["y"], names, strict=True):
                check(decoded.setdefault((method, *pair), name) == name, ("changed decoding", method))
            reason = None
            source = r["query"]
            for step, t in zip("ab", thresholds[method], strict=True):
                values = raw[step]
                limit = 1 if method == "mean" else 2 if step == "a" else 4
                check(len(values) == 6 and all(math.isfinite(v) and abs(v) <= limit+1e-5 for v in values),
                      ("scores", method))
                check(-1 <= t <= 2 and round(t, 2) == t, ("threshold", method, step))
                pairs = r["x" if step == "a" else "y"]
                # Only the original encoding changes the first color's spacing.
                targets = [(method == "original" and j == 0, *pair) for j, pair in enumerate(pairs)]
                for target, v in zip(targets, values, strict=True):
                    saved = links.setdefault((method, step, source, target), v)
                    check(abs(saved-v) < 1e-5, ("nonlocal score", method, step))
                source = targets[values.index(max(values))]
                matches = [j for j, v in enumerate(values) if v >= t]
                if not reason and len(matches) != 1:
                    reason = ("multiple_" if matches else "missing_") + step
            top = max(range(6), key=raw["b"].__getitem__)
            answers[method+"_forced"] = names[top]
            answers[method] = reason or names[top]
        check(r["answers"] == answers, ("decision", r["panel"], r["kind"]))


def calibration(rows, method, step):
    """Use only the two highest scores to reconstruct the count in each grid cell."""
    samples = [[], [], []]
    for r in rows:
        kind = r["kind"]
        if step == "b" and kind in KINDS[2:4]:
            continue
        target = 0 if kind == "missing_"+step else 2 if kind == "multiple_"+step else 1
        samples[target].append(sorted(r["raw"][method][step])[-2:])
    quality = {}
    for i in range(-100, 201):
        rates = [sum((a >= i/100) + (b >= i/100) == target for a, b in group)/len(group)
                 for target, group in enumerate(samples)]
        quality[i] = min(rates), sum(rates)
    best = max(quality.values())
    start = None
    width = 0
    for i, value in quality.items():
        if value != best:
            start = None
            continue
        if start is None:
            start = i
        if i-start+1 > width:
            width, midpoint = i-start+1, (i+start)//2
    return midpoint/100


def bootstrap(n):
    """NumPy PCG64 seed 6010, fixed initial state and increment. No model dependencies."""
    # These constants are np.random.PCG64(6010).state["state"] before its first draw.
    state = 192584762331073038977399158611014046909
    increment = 244784729979745835866304495657123533247
    indices = bytearray()
    check(n in (32, 256), "bootstrap panel count")
    shift = 32 - (n-1).bit_length()
    for _ in range(5000*n//2):
        state = (state*47026247687942121848144207491837523525 + increment) % (1 << 128)
        x = (state ^ (state >> 64)) % (1 << 64)
        r = state >> 122
        value = ((x >> r) | (x << (64-r))) % (1 << 64)
        # Both panel counts are powers of two, so use the high bits of each uint32.
        indices.append((value >> shift) & (n-1))
        indices.append(value >> (32+shift))
    return [bytes(indices[i:i+n]) for i in range(0, len(indices), n)]


def scores(rows, report, samples):
    check(report["scores"].keys() == report["gains"].keys() == ARMS, "report arms")
    panels = {}
    for arm in ARMS:
        hits = [r["answers"][arm] == r["gold"] for r in rows]
        answered = [r["answers"][arm] not in REFUSALS for r in rows]
        correct = [sum(hits[i::6]) for i in range(6)]
        emitted = [sum(answered[i::6]) for i in range(6)]
        panels[arm] = [all(hits[i:i+6]) for i in range(0, len(rows), 6)]
        coarse = sum(correct[:2]) + 4*len(panels[arm]) - sum(emitted[2:])
        expected = dict(correct=correct, emitted=emitted, complete=sum(panels[arm]), coarse=coarse)
        check(report["scores"][arm] == expected, ("metrics", arm, expected))
    for arm, flags in panels.items():
        delta = [a-b for a, b in zip(panels["original"], flags, strict=True)]
        draws = [sum(map(delta.__getitem__, ix))/len(flags) for ix in samples]
        bins = quantiles(draws, n=40, method="inclusive")
        expected = [sum(delta)/len(flags), bins[0], bins[-1]]
        check(all(abs(x-y) < 1e-12 for x, y in zip(report["gains"][arm], expected, strict=True)),
              ("paired intervals", arm))


def verify(out):
    pre, pilot = read(out, "preflight"), read(out, "pilot-rows")
    spec = Path(__file__).resolve().parents[1] / "tasks/00589-memory-insufficient.json"
    check(pre["spec_sha256"] == sha256(spec.read_bytes()).hexdigest(), "changed pilot specification")
    check(pilot.keys() == {"known", "new"}, "pilot coverage")
    thresholds = pre["thresholds"]
    expected = {m: [calibration(pilot["known"], m, t) for t in "ab"] for m in METHODS}
    check(thresholds == expected, ("familiar pilot calibration", expected))
    for n, results in ((32, pre["results"]), (256, read(out, "results"))):
        samples = bootstrap(n)
        check(results.keys() == {"known", "new"}, "panel vocabularies")
        for tag, report in results.items():
            rows = pilot[tag] if n == 32 else read(out, tag)
            facts(rows, tag, n)
            decisions(rows, thresholds)
            scores(rows, report, samples)
            if n == 32:
                correct = report["scores"]["original_forced"]["correct"]
                check(sum(correct[:2]) >= .95*64, ("pilot decoding", tag))
            print("PASS", n, tag, "facts, calibration, link counts, decisions and panel bootstrap")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
