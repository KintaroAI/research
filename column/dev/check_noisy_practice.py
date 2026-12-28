"""Standalone C63 recount, including C61's C32 Boolean ballot reconstruction."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import check_learned_neighbors as audit
import check_noisy_links as audit61


def classify(state, j, layout, hidden):
    if hidden:
        return None
    if state[1] == "0001":
        for i, k in product([0, 8], repeat=2):
            if set(audit.PAIRS[state[0]]) == {layout[j+i], layout[(j+1)%8+k]}:
                return "copy" if i or k else "original"
    return "other"


def details(record, result, hidden):
    layout = record["config"]["layout"]
    rows = [list(map(int, row)) for row in record["training"]]
    fair = [list(map(int, row)) for row in record["tests"]["broken_fair"]]
    totals = Counter()
    for arm in audit.ARMS:
        rec = record["records"][arm]
        for j, trace in enumerate(rec["trace"]):
            a, b = (rec["snapshots"][t][j] for t in ("384", "640"))
            samples = [audit.score([ids[0], *state], row, j)
                       for (ids, *state), row in zip(trace, rows, strict=True)]
            totals[arm] += sum(s[0] for s in samples)
            bins = [0]*16
            for t, sample in enumerate(samples[128:]):
                bins[t//32] += int(sample[0])
            assert result["details"][arm][j] == dict(
                start=classify(a, j, layout, hidden), end=classify(b, j, layout, hidden),
                low_start=a[2], low_end=b[2], low_live=sum(1 for q in trace[384:] if q[2]),
                fair_start=sum(audit.score(a, row, j)[0] for row in fair),
                flags=sum(s[2] for s in samples[384:]), errors=bins)
    return totals


def paired(args):
    k, records, reports = args
    first, last = records["Short"], records["Long"]
    assert first["tests"] == last["tests"] and first["config"] == last["config"]
    for t, (a, b) in enumerate(zip(first["training"], last["training"], strict=True)):
        assert a[24:] == b[24:]
        if t < 128 or t >= 384:
            assert a == b
    for arm in audit.ARMS:
        a, b = first["records"][arm], last["records"][arm]
        for field in ("scores", "links"):
            assert a[field] == b[field]
        for x, y in zip(a["trace"], b["trace"], strict=True):
            assert x[:128] == y[:128]
    totals, decisions = Counter(), {}
    for name, stop in (("Short", 128), ("Long", 384)):
        report, evidence = reports[name], records[name]
        counts, terms = audit61.check_case((k, evidence, report["summary"]), through=stop)
        totals.update(counts)
        lifetime = details(evidence, report, "-hidden-" in k)
        if terms is not None:
            decisions[name] = (*terms, {a: lifetime["Adjusted"] < lifetime[a] for a in audit.ARMS[1:]})
    return totals, decisions


def aggregate(group):
    passed, lifetime, totals = Counter(), Counter(), Counter()
    gains, saved = [], Counter()
    for key, (tests, measures, costs) in group.items():
        passed.update(tests)
        lifetime.update(costs)
        totals.update(measures)
        saved[key[:4]] += measures["n"]
        gains.append(measures["Adjusted"]-measures["Raw"])
    def every(counter):
        return {a: counter[a] == len(group) for a in audit.ARMS[1:]}
    gates = every(passed)
    live = [totals[a+"_live"] for a in ("Adjusted", "Raw")]
    fair = [totals[a+"_fair"] for a in ("Adjusted", "Raw")]
    ok = (gates["Raw"] and sum(gains) > 0 and min(gains) >= 0 and all(saved.values())
          and live[0] < live[1] and fair[0] < fair[1])
    return dict(gates=gates, lifetime=every(lifetime), extra_intact=sum(gains),
                no_reversal=min(gains) >= 0, rescued=dict(saved), live=live, fair=fair, advantage=ok)


def ballot_at(record, j, candidate, stop, flips):
    """Reconstruct one pair's rank immediately after a recorded scene."""
    trace = record["records"]["Adjusted"]["trace"][j]
    left, right = audit.PAIRS[candidate]
    losses = [0]*len(audit.RULES)
    votes = [0]*4
    seen = reserve = 0
    for t, (active, *_) in enumerate(trace[:stop]):
        if candidate not in active:
            continue
        seen += 1
        scene = record["training"][t]
        x = 2*int(scene[left])+int(scene[right])
        report = int(scene[24+j]) ^ int(t in flips)
        votes[x] += 2*report-1
        previous = min(losses)
        for i, rule in enumerate(audit.RULES):
            losses[i] += int(rule[x] != report)
        reserve = min(16, max(-16, reserve+(1 if min(losses) == previous else -16)))
    return dict(loss=min(losses), cutoff=3+seen//32, reserve=reserve,
                filled=4-votes.count(0), checks=seen)


def describe_switches(records, summaries):
    """Post hoc diagnostics. No role or status here is available to the learner."""
    counts = Counter()
    for key, pair in records.items():
        if "-visible-" not in key:
            continue
        record = pair["Long"]
        config = record["config"]
        layout = config["layout"]
        for receiver, linked in enumerate(record["records"]["Raw"]["links"]):
            assert set(linked).isdisjoint(layout[:16:2])
        assert record["records"]["Raw"] == pair["Short"]["records"]["Raw"]
        if "-clean-" in key:
            counts["extra_flips"] += sum(a[p] != b[p] for a, b in zip(
                record["training"][128:384], pair["Short"]["training"][128:384], strict=True)
                for p in layout[:8:2])
        result = summaries[key]["Long"]
        for j, r in enumerate(result["summary"]["stats"]["Adjusted"]["receivers"]):
            if not r["retained"]:
                continue
            trace = record["records"]["Adjusted"]["trace"][j]
            true = audit.PAIRS.index(tuple(sorted([layout[j], layout[(j+1)%8]])))
            exact = [t for t in range(384, 640) if trace[t][0][0] == true and trace[t][1] == "0001"]
            counts["ever"] += bool(exact)
            counts["demoted_exact"] += sum(trace[t][2] for t in exact)
            if result["details"]["Adjusted"][j]["end"] != "copy" or not exact:
                continue
            flips = config["flips"][j] if "-flips-" in key else []
            stop = max(exact)+1
            assert stop < len(trace)
            successor = trace[stop][0][0]
            before, after = (ballot_at(record, j, true, t, flips) for t in (stop-1, stop))
            other = ballot_at(record, j, successor, stop, flips)
            print(key, "receiver", j+1, "exact scenes", min(exact)+1, stop, "count", len(exact),
                  "recent flipped reports", [f+1 for f in flips if stop-16 <= f < stop],
                  "previous reserve", before["reserve"], "original", after, "next", other,
                  "later checks of original", sum(true in x[0] for x in trace[stop:]))
    print("Post hoc counts", dict(counts))


def check(base, out, jobs):
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    files = dict(line.split()[::-1] for line in (out/"SHA256SUMS").read_text().splitlines())
    assert set(files) == {"summary.json", "evidence.json", "comparison.html", "cpu.json"}
    for filename, digest in files.items():
        assert sha256((out/filename).read_bytes()).hexdigest() == digest
    report = json.loads((out/"summary.json").read_text())
    evidence = json.loads((out/"evidence.json").read_text())
    assert evidence["pairs"] == list(map(list, audit.PAIRS))
    records = evidence["cases"]
    summaries = report["cases"]
    keys = sorted("-".join(p) for p in product(("3201", "3202", "6101", "6102", "6301", "6302"),
                  ("visible", "hidden"), ("clean", "flips"), ("2",)))
    assert keys == sorted(records) == sorted(summaries)
    for filename, digest in [
        ("summary", "4038a65b7f1881a9fb4336619c74190da425a42b10354ec37cb47f7c83ff24df"),
        ("evidence", "a99eb563cfb7d52b9faac0be2bc427b66b0d8e42bd4de5948fa17b369996311c")]:
        blob = (base/(filename+".json")).read_bytes()
        assert sha256(blob).hexdigest() == digest == report["reference"][filename]
        prior = json.loads(blob)["cases"]
        for key in keys[:16]:
            new = summaries[key]["Short"]["summary"] if filename == "summary" else records[key]["Short"]
            assert prior[key] == new
        del prior
    print("Exact C61 match for 16 Short cases", flush=True)

    counts, decisions = Counter(), {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        runs = pool.map(paired, ((k, records[k], summaries[k]) for k in keys))
        for key, (n, result) in zip(keys, runs, strict=True):
            counts.update(n)
            if result:
                decisions[key] = result
    tests, survives = {}, True
    for name, members in [("original", keys[:16]), ("fresh", keys[16:])]:
        tests[name] = {}
        for span in ("Short", "Long"):
            group = {k: decisions[k][span] for k in members if "-visible-" in k}
            verdict = aggregate(group)
            tests[name][span] = verdict
            survives &= verdict["advantage"]
    assert report["decision"] == dict(tests=tests, survives=survives)
    describe_switches(records, summaries)
    print("Checked", len(keys), "pairs of runs", dict(counts), "decision", report["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    check(**vars(parser.parse_args()))
