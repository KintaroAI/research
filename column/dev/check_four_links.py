"""C34 audit. Use the C32 independent ballot reconstruction, with a new link audit."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random

import check_learned_neighbors as audit


def profiles(layout, j, chosen, scores):
    core = [layout[j], layout[(j+1)%8]]
    twins = [layout[j+8], layout[8+(j+1)%8]]
    def rank(i):
        return 1+sum(s > scores[i] or (s == scores[i] and p < i)
                     for p, s in enumerate(scores))
    return dict(originals=sum(i in chosen for i in core),
                copies=sum(i in chosen for i in twins),
                rhythm=sum(i in layout[16:] for i in chosen),
                ranks=list(map(rank, core+twins)),
                cut_tie=any(i not in chosen and scores[i] == min(scores[k] for k in chosen)
                            for i in range(24)))


def check_case(key, e, report, old):
    seed, visibility, dose = key.split("-")
    hidden = visibility == "hidden"
    cfg, layout = e["config"], e["config"]["layout"]
    assert old["training"] == e["training"] and old["tests"] == e["tests"]
    assert dict(cfg, fixed=old["config"]["fixed"]) == old["config"]
    rng = Random("layout-"+seed)
    assert rng.sample(range(24), 24) == layout
    draws = [rng.sample(range(24), 6) for _ in range(8)]
    assert list(map(sorted, draws)) == old["config"]["fixed"]
    assert [sorted(p[:4]) for p in draws] == cfg["fixed"]
    rows = audit.audit_rows(seed, layout, e["training"], hidden)
    tests = {k: audit.audit_rows(seed, layout, seq, hidden, k) for k, seq in e["tests"].items()}
    noise = cfg["flips"] if dose == "flips" else [[] for _ in range(8)]
    scores = [audit.rank(rows, j, noise[j]) for j in range(8)]
    counts, outputs = Counter(), {}
    for arm in audit.ARMS:
        rec, stats = e["records"][arm], report["stats"][arm]
        history = old["records"][arm]
        assert rec["scores"] == history["scores"] == ([] if arm == "Wide" else scores)
        if arm in ("Wide", "Open"):
            assert rec == history
        all_votes, messages = [], 0
        for j in range(8):
            if arm in ("Wide", "Open"):
                chosen = list(range(24))
            elif arm == "Fixed":
                chosen = cfg["fixed"][j]
            else:
                i = cfg["permutation"][j] if arm == "Shuffled" else j
                s = scores[i]["Raw" if arm == "Raw" else "Adjusted"]
                ranked = sorted(range(24), key=lambda p: (-s[p], p))
                chosen = sorted(ranked[:4])
                assert sorted(ranked[:6]) == history["links"][j]
                if not hidden and arm in ("Raw", "Adjusted"):
                    assert profiles(layout, j, chosen, s) == report["profiles"][arm][j]
            assert chosen == rec["links"][j]
            assert rec["trace"][j][:128] == history["trace"][j][:128]
            outcomes, calls = audit.audit_receiver(rec, stats, rows, j, noise[j], layout,
                                                    28 if arm == "Wide" else 2, hidden)
            all_votes.append(outcomes)
            messages += calls
        assert messages == stats["messages"] == (36864 if arm == "Wide" else 10240)
        counts["messages"] += messages
        for part, start, end in (("calibration",0,128), ("acquire",128,384), ("broken",384,640)):
            audit.check_totals(stats[part], [v for row in all_votes for v in row[start:end]])
            counts["live"] += 8*(end-start)
        outputs[arm] = [v for row in all_votes for v in row[384:]]
        if not hidden:
            counts[arm] += sum(v[0] for v in outputs[arm])
        for when, step in (("before","384"), ("after","640")):
            for name, probe in tests.items():
                samples = [audit.score(state, row, j) for j, state in enumerate(rec["snapshots"][step])
                           for row in probe]
                counts["probes"] += len(samples)
                audit.check_totals(stats["probes"][when][name], samples)
    if hidden:
        assert not report["checks"] and "profiles" not in report
        return counts, {}, {}
    groups = report["profiles"]
    count = {k: sum(p["originals"] == 2 for p in v) for k, v in groups.items()}
    counts["saved"] = sum(a["originals"] == 2 and b["originals"] != 2 and b["rhythm"] > 0
                          for a, b in zip(groups["Adjusted"], groups["Raw"], strict=True))
    passed = {}
    for arm in audit.ARMS[1:]:
        a, b = outputs["Adjusted"], outputs[arm]
        joint = [(x[0],y[0]) for x,y in zip(a,b,strict=True) if not (x[1] or y[1])]
        l, r = map(sum, zip(*joint))
        x, y = [report["stats"][k]["probes"]["after"]["broken_fair"]["errors"]
                for k in ("Adjusted", arm)]
        assert report["checks"][arm] == dict(strict_n=len(joint), adjusted=l, control=r,
            stream=counts["Adjusted"] < counts[arm], strict=l < r, fair=x < y)
        passed[arm] = l < r and counts["Adjusted"] < counts[arm] and x < y
    return counts, count, passed


def inspect_limits(evidence, baseline):
    """Post-run diagnostics. Does shortening the list remove an actual decoy?"""
    visible = [case for key, case in evidence["cases"].items() if "visible" in key]
    for arm in ("Adjusted", "Raw"):
        gaps, intact = [], 0
        for case in visible:
            rec = case["records"][arm]
            layout = case["config"]["layout"]
            for j, links in enumerate(rec["links"]):
                required = {layout[pos+offset] for pos in (j, (j+1)%8) for offset in (0,8)}
                intact += set(links) == required
                scores = sorted(rec["scores"][j][arm], reverse=True)
                gaps.append(scores[3]-scores[4])
        print(arm, "kept both originals and copies", intact, "minimum fourth-to-fifth gap", min(gaps))
    print("Identical visible trajectories", sum(c["records"]["Adjusted"] == c["records"]["Raw"]
                                                for c in visible))
    for width, source in ((6, baseline), (4, evidence)):
        for arm in ("Adjusted", "Raw"):
            losses = {}
            for key, case in source["cases"].items():
                if "visible" not in key:
                    continue
                rec = case["records"][arm]
                for j, state in enumerate(rec["snapshots"]["640"]):
                    n = sum(audit.score(state, list(map(int, row)), j)[0]
                            for row in case["tests"]["broken_fair"])
                    if n:
                        losses[key, j+1] = n
            print(width, arm, "visible final fair losses by receiver", losses)


def check(base, out):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    hashes = dict(row.split()[::-1] for row in (out/"SHA256SUMS").read_text().splitlines())
    assert set(hashes) >= {"evidence.json", "summary.json", "cpu.json"}
    for name, h in hashes.items():
        assert sha256((out/name).read_bytes()).hexdigest() == h
    report = json.loads((out/"summary.json").read_text())
    evidence = json.loads((out/"evidence.json").read_text())
    blob = (base/"evidence.json").read_bytes()
    assert sha256(blob).hexdigest() == "08d316bf49e9fd326856f730fbdd3dbbe81d9925b5ffcc9e1a5698fb2da0f005"
    baseline = json.loads(blob)
    assert evidence["pairs"] == baseline["pairs"] == list(map(list, audit.PAIRS))
    cases = {"-".join(p) for p in product(("3201","3202"), ("visible","hidden"), ("clean","flips"))}
    assert cases == set(evidence["cases"]) == set(report["cases"])
    tallies, change = Counter(), []
    gates = dict.fromkeys(audit.ARMS[1:], True)
    for k in sorted(cases):
        counts, retained, passed = check_case(k, evidence["cases"][k], report["cases"][k],
                                             baseline["cases"][k])
        tallies.update(counts)
        if retained:
            change.append(retained["Adjusted"] - retained["Raw"])
            for name in gates:
                gates[name] &= passed[name]
    assert gates == report["gates"]
    assert report["decision"] == dict(extra_intact=sum(change), no_reversal=min(change) >= 0,
        rescued_with_decoy=tallies["saved"], advantage=gates["Raw"] and
        sum(change) > 0 and min(change) >= 0 and tallies["saved"] > 0)
    inspect_limits(evidence, baseline)
    print("Reconstructed", dict(tallies), "gates", gates, report["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    check(**vars(parser.parse_args()))
