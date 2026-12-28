"""C67 audit. No learner imports. Check every vote and independently replay queue choices."""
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
import check_waiting_pairs as audit64

METHODS = ("Count", "Wait", "Local")


class Queue:
    def __init__(self, records, details):
        self.arms = iter(audit.ARMS)
        self.records, self.details = records, details

    def __call__(self, j, t, active, leader, seen):
        if t == 128:
            if j == 0:
                self.arm = next(self.arms)
            self.order = sorted(active)
        # audit_receiver reconstructs every pair's rank and verifies that this bit
        # equals the demotion status of the maximum, including when all fail.
        low = self.records[self.arm]["trace"][j][t][2]
        self.order.remove(leader)
        waited = self.order[0]
        counted = min(self.order, key=lambda p: (seen[p], p))
        code = ("W" if low else "C") if waited != counted else ("w" if low else "c")
        assert code == self.details[self.arm][j]["branches"][t-128]
        take = waited if low else counted
        self.order.remove(take)
        self.order.extend(sorted((leader, take)))
        return take


def compare(records, reports, hidden):
    local = records["Local"]
    rows = [list(map(int, row)) for row in local["training"]]
    layout = local["config"]["layout"]
    for name in METHODS[:2]:
        for key in ("config", "tests", "training"):
            assert records[name][key] == local[key]
    for arm in audit.ARMS:
        votes = {}
        for name in METHODS:
            rec = records[name]["records"][arm]
            test = local["records"][arm]
            assert rec["links"] == test["links"] and rec["scores"] == test["scores"]
            votes[name] = []
            for j, trace in enumerate(rec["trace"]):
                d = reports[name]["details"][arm][j]
                target = audit.PAIRS.index(tuple(sorted([layout[j], layout[(j+1)%8]])))
                assert trace[:128] == test["trace"][j][:128]
                if name != "Local":
                    changes = [t for t in range(128,640) if trace[t][0] != test["trace"][j][t][0]]
                    assert reports["Local"]["details"][arm][j]["first_"+name] == (
                        changes[0]+1 if changes else None)
                else:
                    assert len(d["branches"]) == 512
                final = rec["snapshots"]["640"][j]
                if not hidden:
                    assert audit64.inspect_exits(trace, final, target) == d["exits"]
                states = audit64.state(trace, final)
                votes[name].extend(audit.score(states[t], rows[t], j) for t in range(384, 640))
        for name in METHODS[:2]:
            common = [(a[0], b[0]) for a, b in zip(votes[name], votes["Local"], strict=True)
                      if not a[1] and not b[1]]
            a, b = map(sum, zip(*common))
            assert reports["strict"][name][arm] == dict(n=len(common), control=a, local=b)


def verify(args):
    key, span, records, reports = args
    hidden = "-hidden-" in key
    compare(records, reports, hidden)
    totals, measures = Counter(), {}
    for name in METHODS:
        e, r = records[name], reports[name]
        challenger = {"Count": None, "Wait": audit64.Queue(),
                      "Local": Queue(e["records"], r["details"])}[name]
        n, terms = audit61.check_case((key, e, r["summary"]), through=128 if span=="Short" else 384,
                                     challenger=challenger)
        totals.update(n)
        extra = {"first_Count", "first_Wait", "branches", "exits"}
        detail = {a: [{k: v for k, v in d.items() if k not in extra} for d in receivers]
                  for a, receivers in r["details"].items()}
        life = audit63.details(e, dict(details=detail), hidden)
        if not hidden:
            measures[name] = (*terms, {a: life["Adjusted"] < life[a] for a in audit.ARMS[1:]})
    return key, span, totals, measures


def decisions(report, verified, seeds, span):
    keys = [k for k in verified if k[:4] in seeds and "-visible-" in k]
    controls = {m: audit63.aggregate({k: verified[k][span][m] for k in keys}) for m in METHODS}
    comparisons = {}
    for method in METHODS[:2]:
        differences = {s: [0]*4 for s in seeds}
        for k in keys:
            item = report["cases"][k][span]
            vals = differences[k[:4]]
            for name, side, sign in ((method, "control", 1), ("Local", "local", -1)):
                stats = item[name]["summary"]["stats"]["Adjusted"]
                vals[0] += sign*stats["broken"]["errors"]
                vals[1] += sign*item["strict"][method]["Adjusted"][side]
                vals[2] += sign*sum(stats[stage]["errors"] for stage in ("calibration","acquire","broken"))
                vals[3] += sign*sum(item[name]["summary"]["fair"]["Adjusted"])
        gains = dict(zip(("live","strict","lifetime","fair"),map(sum,zip(*differences.values()))))
        passes = all(v > 0 for v in gains.values()) and min(v[0] for v in differences.values()) >= 0
        comparisons[method] = dict(gains=gains, by_seed=differences, passes=passes)
    trans = {}
    for method in ("Wait", "Local"):
        exits = exact = 0
        for k in keys:
            v = report["cases"][k][span][method]
            exits += sum(len(d["exits"]) for d in v["details"]["Adjusted"])
            exact += sum(d["recovery"] is not None for d in v["summary"]["stats"]["Adjusted"]["receivers"])
        trans[method] = dict(exits=exits, exact=exact)
    trans["passes"] = trans["Wait"]["exact"] <= trans["Local"]["exact"] and trans["Wait"]["exits"] > trans["Local"]["exits"]
    return dict(controls=controls, versus=comparisons, transitions=trans)


def check(base, out, jobs):
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    manifest = dict(s.split()[::-1] for s in (out/"SHA256SUMS").read_text().splitlines())
    assert set(manifest) == {"comparison.html", "summary.json", "cpu.json", "evidence.json"}
    for name, h in manifest.items():
        assert sha256((out/name).read_bytes()).hexdigest() == h
    report = json.loads((out/"summary.json").read_text())
    evidence = json.loads((out/"evidence.json").read_text())
    assert evidence["pairs"] == list(map(list, audit.PAIRS))
    old = {}
    for name, digest in [
        ("summary", "4c7722f70e5c5311bf929b2c12c93a666473b61189297aee6fb67cb989e62758"),
        ("evidence", "603231a62b85ca342d9227da573d495bd0863febd7ddb07eee3a54c391e98876")]:
        blob = (base/(name+".json")).read_bytes()
        assert sha256(blob).hexdigest() == report["reference"][name] == evidence["reference"][name] == digest
        old[name] = json.loads(blob)["cases"]
        del blob
    cohorts = {"original": ("3201","3202","6101","6102","6301","6302","6401","6402","6403","6404"),
               "fresh": ("6701","6702","6703","6704")}
    keys = sorted("-".join(p) for p in product(cohorts["original"]+cohorts["fresh"],
                                              ("visible","hidden"),("clean","flips"),("2",)))
    assert sorted(report["cases"]) == sorted(evidence["cases"]) == keys
    assert sorted(old["summary"]) == sorted(old["evidence"]) == keys[:40]
    tasks = []
    for k in keys:
        for span in ("Short", "Long"):
            e = evidence["cases"][k][span].copy()
            r = report["cases"][k][span]
            if k in old["summary"]:
                assert set(e) == {"Local"}
                for name in METHODS[:2]:
                    assert old["summary"][k][span][name] == r[name]
                    e[name] = old["evidence"][k][span][name]
            assert set(e) == set(METHODS)
            tasks.append((k, span, e, r))
    print("All 160 C64 controls pinned. Checking 336 histories.", flush=True)
    totals, verified = Counter(), {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for index, (k, span, n, measures) in enumerate(pool.map(verify, tasks), 1):
            totals.update(n)
            verified.setdefault(k,{})[span] = measures
            if index%28 == 0:
                print("Checked", index, "sets of three schedules", flush=True)
    groups = {label: {span: decisions(report, verified, members, span) for span in ("Long", "Short")}
              for label, members in cohorts.items()}
    success = all(r["passes"] for g in groups.values() for r in g["Long"]["versus"].values())
    mechanism = all(g["Long"]["transitions"]["passes"] for g in groups.values())
    assert report["decision"] == dict(groups=groups, recommend=success, fewer_exits=mechanism)
    print("Reconstructed", dict(totals), "adoption", success, "transitions", mechanism)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=4)
    check(**vars(p.parse_args()))
