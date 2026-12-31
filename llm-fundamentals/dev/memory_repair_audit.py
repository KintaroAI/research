"""F599. Independently trace both lookups and recount the saved answers on CPU."""
import json
import math
from pathlib import Path
import random
import sys

import numpy as np

from memory_audit import check
from memory_boxes import scenes
from memory_recall_audit import timeline


SHUFFLES = ("shuffle599", "shuffle600", "shuffle601")
FITS = {"student", *SHUFFLES}
FIRST = FITS | {"teacher", "fixed", "position", "oracle", "student_retry", "fixed_retry"}
WIDE = {"wide", "wide_oracle"}
ARMS = FIRST | WIDE | {"unrelated", "recent", "stale"}


def read(out, name):
    return json.loads((out / (name + ".json")).read_text())


def training(out):
    fit, labels = read(out, "fit"), read(out, "labels")
    rng = random.Random(599)
    correct = valid = 0
    for s, token, slot in zip(scenes("train", 4096), labels["answers"], labels["slots"], strict=True):
        q, a, b = (rng.randrange(2) for _ in range(3))
        choices = s["names"][::1-2*(b ^ s["order_b"])]
        check(slot == (choices.index(token) if token in choices else -1), "teacher label")
        valid += slot >= 0
        correct += token == s["names"][q ^ a ^ b]
    check((fit["n"], fit["n_labels"], fit["teacher_correct"]) == (4096, valid, correct), "fit data")
    check(fit["coefficients"].keys() == FITS, "training arms")
    for arm, f in fit["coefficients"].items():
        w = f["values"]
        check(len(w) == 6 and any(w) and all(map(math.isfinite, w)), ("routing weights", arm))
        check(0 <= f["loss"] < math.inf and .5 <= f["confidence"] <= 1, ("fit", arm))


def first_hop(rows, prior, sources):
    """Check exactly which F598 record and token entered every second read."""
    timeline(sources, prior, 128)
    selected = {}
    for i, (r, ref) in enumerate(zip(rows, prior, strict=True)):
        check({k: r[k] for k in ref} == dict(ref, arms={"discrete": ref["arms"]["discrete"]}),
              ("F598 replay", i))
        active = r["refs"]["peak"] is not None
        key = r["refs"]["peak" if active else "literal"]
        x, y = r["a_words"], r["b_words"]
        for text, words in ((r["left"], x), (sources[key][1], y)):
            check(len(words) == 4 and selected.setdefault(text, words) == words, ("word slots", i))
            for j, clause in enumerate(text[:-1].split(". ")):
                check(set(words[2*j:2*j+2]) <= set(clause.split()), ("out-of-clause word", i))
        matches = [j for j in (0, 1) if x[2*j+1] == r["query"]]
        same = y[2*matches[0]+1] if matches else None
        owners = [y[2*k+1] for j in matches for k in (0, 1) if x[2*j] == y[2*k]]
        fixed = owners[0] if len(matches) == len(owners) == 1 else None
        expected = dict(teacher=ref["arms"]["discrete"]["top"] if active else None,
                        oracle=r["names"][r["gold"]], position=same if active else None,
                        fixed=fixed if active else None, fixed_retry=fixed)
        check(r["probabilities"].keys() == FITS, ("fits", i))
        for arm, p in r["probabilities"].items():
            check(len(p) == 2 and min(p) >= 0 and abs(sum(p)-1) < 1e-6, ("probabilities", i, arm))
            winner = y[3 if p[1] > p[0] else 1]
            expected[arm] = winner if active else None
            if arm == "student":
                expected["student_retry"] = winner
        check(r["first"] == expected, ("first decision", i))


def second_hop(rows, events, cases):
    """Rebuild the name index in write order. Never consult a later snapshot."""
    check(len(cases) == 4*len(rows), "case count")
    visits = {}
    for i, r in enumerate(rows):
        visits.setdefault(r["cutoff"], []).append(i)
    check(len(events) == 20*len(visits), "schedule count")
    latest, tokens = {}, {}
    for visit, (_, indices) in enumerate(sorted(visits.items())):
        names = rows[indices[0]]["names"]
        old = 20*visit + 9
        cities = cases[4*indices[0]]["cities"]
        check(len(set(cities)) == len(cities) == 2 and len(indices) == 4, ("visit", visit))
        for phase in (0, 1):
            t = old + 10*phase
            block = events[t-9:t+1]
            check({e["name"] for e in block[:2]} == set(names) and
                  len({e["name"] for e in block}) == 10, ("writers", t))
            for j, e in enumerate(block, start=t-9):
                name, days, places = e["name"], e["days"], e["cities"]
                check(sorted(days) == [0, 1] and sorted(places) == sorted(cities), ("schedule", j))
                words = (name, days[0], places[0], days[1], places[1])
                for token, word in zip(e["ids"], words, strict=True):
                    check(type(token) is int and token >= 0 and tokens.setdefault(word, token) == token,
                          ("schedule IDs", j))
                latest[name] = j
            if phase == 0:
                earlier = latest.copy()

            def city(idx, day):
                return events[idx]["cities"][events[idx]["days"].index(day)]

            check(len({city(latest[n], 0) for n in names}) == 2, ("same schedules", t))
            if phase:
                check(all(city(earlier[n], 0) != city(latest[n], 0) for n in names), ("not swapped", t))
            for i in indices:
                r = rows[i]
                truth = latest[r["names"][r["gold"]]]
                active = r["refs"]["peak"] is not None
                refs = {k: latest.get(name) for k, name in r["first"].items()}
                recent = t-8 if active else None
                refs.update(stale=earlier.get(r["first"]["teacher"]), recent=recent, wide=recent,
                            unrelated=t if active else None, wide_oracle=truth)
                for day in (0, 1):
                    c = cases[4*i+2*phase+day]
                    where = (i, phase, day)
                    check((c["i"], c["phase"], c["day"]) == where, ("case", where))
                    check((c["old"], c["cutoff"], c["truth"]) == (old, t, truth), ("times", where))
                    check(c["cities"] == cities and c["gold"] == cities.index(city(truth, day)),
                          ("city", where))
                    check(c["refs"] == refs and c["answers"].keys() == ARMS, ("routes", where))
    check(len(tokens) == len(set(tokens.values())), "ID collision")


def outcomes(rows, cases):
    hits = {a: [] for a in ARMS}
    strict = {a: [] for a in ARMS}
    unrestricted = {a: [] for a in ARMS}
    counts = {a: dict(count=0, top=0, positions=0, paths=0) for a in ARMS}
    calls = {"broad": {}, "short": {}}
    for c in cases:
        r, k = rows[c["i"]], c["gold"]
        for arm, ref in c["refs"].items():
            answer = c["answers"][arm]
            check((answer is None) == (ref is None), ("missing prediction", arm))
            correct = top = False
            if answer is not None:
                x, y = answer["logits"]
                check(math.isfinite(x) and math.isfinite(y) and isinstance(answer["top"], str) and
                      type(answer["positions"]) is int and answer["positions"] > 0, ("logits", arm))
                cache = calls["broad" if arm in WIDE else "short"]
                key = (ref, c["day"], c["i"] if arm in WIDE else r["query"], tuple(c["cities"]))
                check(cache.setdefault(key, answer) == answer, ("reader mismatch", arm))
                top = answer["top"] == c["cities"][k]
                counts[arm]["count"] += 1
                counts[arm]["positions"] += answer["positions"]
                counts[arm]["top"] += top
                correct = x > y if k == 0 else y > x
            hits[arm].append(correct)
            first = r["refs"]["peak"]
            if first is None and arm.endswith("_retry"):
                first = r["refs"]["literal"]
            valid = first == r["truth"] or arm in ("oracle", "wide_oracle")
            exact = valid and ref == c["truth"]
            counts[arm]["paths"] += exact
            strict[arm].append(exact and correct)
            unrestricted[arm].append(exact and top)
    for arm in ARMS:
        counts[arm].update(strict_top=sum(unrestricted[arm]), top_complete=int(blocks(unrestricted[arm]).sum()))
    return hits, strict, counts, {k: len(v) for k, v in calls.items()}


def blocks(flags):
    return np.asarray(flags).reshape(-1, 32).all(1).astype(float)


def paired(a, b, report):
    diff = a - b
    draws = np.random.default_rng(5990).integers(len(diff), size=(5000, len(diff)))
    lower, upper = np.percentile(diff[draws].mean(1), [2.5, 97.5])
    check(len(report) == 3 and np.allclose(report, [diff.mean(), lower, upper], rtol=0, atol=1e-12),
          ("paired gains", report))


def owners(rows, report):
    check(report.keys() == FIRST, "owner arms")
    rates = {}
    for arm in FIRST:
        correct = [r["first"][arm] == r["names"][r["gold"]] for r in rows]
        rates[arm] = np.asarray(correct).reshape(-1, 8).mean(1)
        ix = [i for i, r in enumerate(rows) if r["first"][arm] is not None]
        stats = dict(n=len(rows), correct=sum(correct), emitted=len(ix))
        if arm in FITS:
            probs = [max(rows[i]["probabilities"][arm]) for i in ix]
            margins = [(2*p-1) if correct[i] else (1-2*p) for p, i in zip(probs, ix, strict=True)]
            stats.update(confident=sum(p >= .9 for p in probs), confidence=math.fsum(probs)/len(ix),
                         margin=math.fsum(margins)/len(ix))
        check(stats.keys() == report[arm].keys() and
              all(abs(report[arm][k]-v) < 1e-12 for k, v in stats.items()), ("owner metrics", arm))
    return rates


def scores(rows, cases, report):
    check(report["scores"].keys() == ARMS, "score arms")
    hits, strict, totals, calls = outcomes(rows, cases)
    check(calls == report["calls"], "unique reader calls")
    opposite = [r["order_a"] != r["order_b"] for r in rows[::8]]
    check(sum(opposite) == report["opposite"], "order count")
    answers = {k: blocks(v) for k, v in hits.items()}
    complete = {k: blocks(v) for k, v in strict.items()}
    for arm in ARMS:
        counts = totals[arm]
        counts.update(rows=sum(hits[arm]), strict=sum(strict[arm]), groups=int(answers[arm].sum()),
                      complete=int(complete[arm].sum()), opposite=int(complete[arm][opposite].sum()))
        check(report["scores"][arm] == counts, ("scores", arm, counts))
    changes = list(zip(hits["teacher"], hits["stale"], strict=True))
    check(report["repaired"] == changes.count((True, False)) and
          report["broken"] == changes.count((False, True)), "corrections")
    check(report["gains"].keys() == {"stale", "unrelated", "recent", *WIDE}, "control arms")
    for arm, gain in report["gains"].items():
        paired(answers["teacher"], answers[arm], gain)
    rates = owners(rows, report["owners"])
    check(report["tests"].keys() == {"owner", "strict"}, "helper gains")
    for metric, values in (("owner", rates), ("strict", complete)):
        tests = report["tests"][metric]
        check(tests.keys() == {"teacher", "fixed", "position", "shuffled"}, metric)
        values["shuffled"] = sum(values[k] for k in SHUFFLES)/len(SHUFFLES)
        for arm, gain in tests.items():
            paired(values["student"], values[arm], gain)


def lookups(events, report):
    """Count two reads per emitted owner. AVL replay verifies the precise descent costs."""
    expected = {arm: 2*s["emitted"] for arm, s in report["owners"].items()}
    expected.update(write=len(events), stale=expected["teacher"])
    cost = report["cost"]
    height = cost["height"]
    check(math.log2(len(events)+1) <= height <= 2*math.log2(len(events)+1), "index height")
    check(cost.keys() == {*expected, "height"}, "index counters")
    for arm, n in expected.items():
        stats = cost[arm]
        check(stats["n"] == n and 0 < stats["mean"] <= stats["maximum"] <= height,
              ("lookup budget", arm))


def verify(out):
    data = out.parents[1] / "exp_00598/001_recall"
    results = read(out, "results")
    training(out)
    pre = read(out, "preflight")
    pilot = pre["results"]["known"]
    style = max(pilot["prompts"], key=lambda k: (pilot["prompts"][k]["groups"],
                                                 pilot["prompts"][k]["rows"], k=="city"))
    chosen = pilot["prompts"][style]
    check(style == pre["style"] and pilot["owner"] >= .8 and chosen["rows"] >= .85*1024 and
          chosen["groups"] >= 16, "qualification")
    for tag in ("known", "new"):
        check(results[tag]["style"] == style, ("changed prompt", tag))
        rows, events, cases = (read(out, tag+"-"+part) for part in ("rows", "events", "cases"))
        first_hop(rows, read(data, tag+"-rows"), read(data, tag+"-sources"))
        second_hop(rows, events, cases)
        scores(rows, cases, results[tag])
        lookups(events, results[tag])
        print("PASS", tag, "owner labels, both versions, all routes, counts and paired intervals")


if __name__ == "__main__":
    verify(Path(sys.argv[1]).resolve())
