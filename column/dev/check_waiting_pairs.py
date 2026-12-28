"""C64 standalone audit. Rebuild clocks by queue order and ballots by Boolean losses."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import check_learned_neighbors as audit
import check_noisy_links as audit61
import check_noisy_practice as audit63


class Queue:
    """Oldest first, ties reinserted in ID order. No timestamps or learner imports."""
    def __init__(self, intervention=None):
        self.intervention = intervention

    def __call__(self, j, t, active, leader, seen):
        if t == 128:
            self.order = sorted(active)
        self.order.remove(leader)
        pick = self.order[0]
        if self.intervention is not None:
            who, stop, method = self.intervention
            if who != j or t < stop or method == "Once":
                pick = min(self.order, key=lambda i: (seen[i], i))
            if who == j and t == stop and method == "Once":
                pick = self.previous
        self.previous = leader
        self.order.remove(pick)
        self.order.extend(sorted((leader, pick)))
        return pick


def state(trace, final):
    return [[ids[0], *s] for ids, *s in trace]+[final]


def inspect_exits(trace, final, true):
    series = state(trace, final)
    events = []
    next_checked = next_leading = None
    for t in range(639, 383, -1):
        leader = series[t][:2] == [true, "0001"]
        if leader and series[t+1][0] != true:
            events.append(dict(scene=t+1,
                checked=None if next_checked is None else next_checked-t,
                back=None if next_leading is None else next_leading-(t+1)))
        if true in trace[t][0]:
            next_checked = t
        if series[t+1][:2] == [true, "0001"]:
            next_leading = t+1
    return events[::-1]


def direct(records, reports, hidden):
    a, b = records["Count"], records["Wait"]
    for key in ("config", "tests", "training"):
        assert a[key] == b[key]
    layout = a["config"]["layout"]
    rows = [list(map(int, row)) for row in a["training"]]
    for arm in audit.ARMS:
        control, wait = a["records"][arm], b["records"][arm]
        for key in ("scores", "links"):
            assert control[key] == wait[key]
        n = left = right = 0
        for j in range(8):
            true = audit.PAIRS.index(tuple(sorted([layout[j], layout[(j+1)%8]])))
            assert control["trace"][j][:128] == wait["trace"][j][:128]
            outputs = []
            for name, rec in (("Count", control), ("Wait", wait)):
                trace, final = rec["trace"][j], rec["snapshots"]["640"][j]
                if not hidden:
                    expected = inspect_exits(trace, final, true)
                    assert reports[name]["details"][arm][j]["exits"] == expected
                    if name == "Wait" and len(rec["links"][j]) == 4:
                        for event in expected:
                            if event["scene"] <= 634:
                                assert event["checked"] is not None and event["checked"] <= 6
                seq = state(trace, final)
                outputs.append([audit.score(seq[t], rows[t], j) for t in range(384, 640)])
            for u, v in zip(*outputs, strict=True):
                if not (u[1] or v[1]):
                    n += 1
                    left += u[0]
                    right += v[0]
        assert reports["strict"][arm] == dict(n=n, Count=left, Wait=right)


def verify_trial(args):
    key, evidence, results = args
    hidden = "-hidden-" in key
    totals, groups = Counter(), {}
    for span, stop in (("Short", 128), ("Long", 384)):
        direct(evidence[span], results[span], hidden)
        groups[span] = {}
        for method in ("Count", "Wait"):
            item = results[span][method]
            e = evidence[span][method]
            counts, terms = audit61.check_case((key, e, item["summary"]), through=stop,
                                               challenger=Queue() if method == "Wait" else None)
            totals.update(counts)
            data = {a: [{k: x for k, x in r.items() if k != "exits"} for r in rr]
                    for a, rr in item["details"].items()}
            life = audit63.details(e, dict(details=data), hidden)
            if not hidden:
                wins = {a: life["Adjusted"] < life[a] for a in audit.ARMS[1:]}
                groups[span][method] = (*terms, wins)
    return totals, groups


def verify_replays(archive, results):
    counts = Counter()
    for seed, receiver, stop in [(3202, 8, 557), (6102, 2, 555), (6302, 5, 504)]:
        key = f"{seed}-visible-flips-2"
        trials = archive["cases"][key]["Long"]
        source = trials["Count"]
        layout = source["config"]["layout"]
        rows = [list(map(int, row)) for row in source["training"]]
        tests = {k: [list(map(int, row)) for row in seq] for k, seq in source["tests"].items()}
        j = receiver-1
        target = audit.PAIRS.index(tuple(sorted([layout[j], layout[(j+1)%8]])))
        recs = {name: trial["records"]["Adjusted"] for name, trial in trials.items()}
        base = recs["Count"]
        for method in ("Once", "Switch"):
            item = archive["diagnostics"][key][method]
            rec, stats = item["record"], item["stats"]
            recs[method] = rec
            assert rec["links"] == base["links"] and rec["scores"] == base["scores"]
            votes = []
            checker = Queue((j, stop, method))
            for i in range(8):
                if i == j:
                    assert rec["trace"][i][:stop] == base["trace"][i][:stop]
                else:
                    assert rec["trace"][i] == base["trace"][i]
                samples, calls = audit.audit_receiver(rec, stats, rows, i, source["config"]["flips"][i],
                                                       layout, 2, False, challenger=checker)
                votes.append(samples)
                counts["messages"] += calls
                counts["live"] += len(samples)
            assert stats["messages"] == 10240
            for segment, lo, hi in (("calibration",0,128), ("acquire",128,384), ("broken",384,640)):
                audit.check_totals(stats[segment], [v for seq in votes for v in seq[lo:hi]])
            for label, when in (("before", "384"), ("after", "640")):
                for name, probe in tests.items():
                    samples = [audit.score(s, row, i) for i, s in enumerate(rec["snapshots"][when])
                               for row in probe]
                    audit.check_totals(stats["probes"][label][name], samples)
                    counts["frozen"] += len(samples)
        diagnostics = {}
        for name, rec in recs.items():
            trace, last = rec["trace"][j], rec["snapshots"]["640"][j]
            states = state(trace, last)
            diff = [t+1 for t in range(640) if trace[t] != base["trace"][j][t]]
            checks = [t+1 for t in range(stop, 640) if target in trace[t][0]]
            exact = [t for t in range(stop, 641) if states[t][:2] == [target, "0001"]]
            stable = None
            for t in range(640, stop-1, -1):
                if t not in exact:
                    break
                stable = t
            diagnostics[name] = dict(first_change=diff[0] if diff else None,
                same_exit=states[stop-1][:2] == [target, "0001"] and states[stop][0] != target,
                next_check=checks[0] if checks else None, exact_after=exact[0] if exact else None,
                stable_after=stable, live=sum(audit.score(states[t], rows[t], j)[0] for t in range(stop, 640)),
                fair=sum(audit.score(last, row, j)[0] for row in tests["broken_fair"]))
        assert results["diagnostics"][key] == dict(receiver=receiver, stop=stop, scores=diagnostics)
    print("Additional retrospective calls and scores", dict(counts))


def verify_decisions(groups, report):
    checked, success = {}, True
    for label, seeds in (("original", ("3201", "3202", "6101", "6102", "6301", "6302")),
                         ("fresh", ("6401", "6402", "6403", "6404"))):
        keys = [k for k in groups if k[:4] in seeds and "-visible-" in k]
        checked[label] = {}
        for span in ("Short", "Long"):
            controls = {m: audit63.aggregate({k: groups[k][span][m] for k in keys}) for m in ("Count", "Wait")}
            signed = {s: [0]*4 for s in seeds}
            for k in keys:
                result = report["cases"][k][span]
                for m, sign in (("Count", 1), ("Wait", -1)):
                    r = result[m]["summary"]["stats"]["Adjusted"]
                    signed[k[:4]][0] += sign*r["broken"]["errors"]
                    signed[k[:4]][1] += sign*result["strict"]["Adjusted"][m]
                    signed[k[:4]][2] += sign*sum(r[phase]["errors"] for phase in ("acquire", "broken", "calibration"))
                    signed[k[:4]][3] += sign*sum(result[m]["summary"]["fair"]["Adjusted"])
            gains = dict(zip(["live", "strict", "lifetime", "fair"], map(sum, zip(*signed.values()))))
            passed = all(d > 0 for d in gains.values()) and min(x[0] for x in signed.values()) >= 0
            checked[label][span] = dict(controls=controls, by_seed=signed, gains=gains, passes=passed)
            print(label, span, gains, "passes", passed)
            if span == "Long":
                success &= passed
    assert report["decision"] == dict(groups=checked, recommend=success)


def check(base, out, jobs):
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    files = dict(line.split()[::-1] for line in (out/"SHA256SUMS").read_text().splitlines())
    assert set(files) == {"summary.json", "evidence.json", "comparison.html", "cpu.json"}
    for name, digest in files.items():
        assert sha256((out/name).read_bytes()).hexdigest() == digest
    archive = json.loads((out/"evidence.json").read_text())
    report = json.loads((out/"summary.json").read_text())
    keys = sorted("-".join(fields) for fields in product(
        ("3201","3202","6101","6102","6301","6302","6401","6402","6403","6404"),
        ("visible","hidden"), ("clean","flips"), ("2",)))
    assert sorted(archive["cases"]) == sorted(report["cases"]) == keys
    assert archive["pairs"] == list(map(list, audit.PAIRS))
    for name, digest in [
        ("summary", "03b0578fa3fdcc27a5c65499d1902050daec396b776649f049312708ef910592"),
        ("evidence", "c12955bdbe42760073c415c885e0a82bd5f41894be2daf0e1e8f7342467c5161")]:
        blob = (base/(name+".json")).read_bytes()
        assert sha256(blob).hexdigest() == report["reference"][name] == digest
        prior = json.loads(blob)["cases"]
        assert sorted(prior) == keys[:24]
        for key in prior:
            for span in ("Short", "Long"):
                if name == "summary":
                    assert prior[key][span]["summary"] == report["cases"][key][span]["Count"]["summary"]
                else:
                    assert prior[key][span] == archive["cases"][key][span]["Count"]
        del prior
    print("Exact C63 match on all 48 Count runs", flush=True)
    counts, groups = Counter(), {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        tasks = ((k, archive["cases"][k], report["cases"][k]) for k in keys)
        for key, (tally, terms) in zip(keys, pool.map(verify_trial, tasks), strict=True):
            counts.update(tally)
            groups[key] = terms
    print("All online calls and scores", dict(counts))
    verify_decisions(groups, report)
    verify_replays(archive, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=4)
    check(**vars(p.parse_args()))
