"""C61 independent recount. Uses C32's exhaustive Boolean ballot audit, no runner imports."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random

import check_four_links as audit34
import check_learned_neighbors as audit


def check_config(seed, cfg):
    rng = Random("layout-"+seed)
    layout = rng.sample(range(24), 24)
    fixed = [sorted(rng.sample(range(24), 6)[:4]) for _ in range(8)]
    order = list(range(8))
    while any(j == target for j, target in enumerate(order)):
        order = rng.sample(range(8), 8)
    flips = [sorted(rng.sample(range(640), 6)) for _ in range(8)]
    assert cfg == dict(layout=layout, fixed=fixed, permutation=order, flips=flips)


def check_sensor(seed, layout, hidden, eighths, source, *, through=128):
    """Undo the independent mask. Require every sender AND every target to match C34."""
    rng = Random("C61-observation-"+seed)
    rows = [list(map(int, r)) for r in source]
    clean = [row[:] for row in rows]
    for t in range(through):
        mask = [draw < int(eighths) for draw in (rng.randrange(8) for _ in range(4))]
        for i in range(0, 16, 2):
            clean[t][layout[i]] ^= mask[(i % 8)//2]
    audit.audit_rows(seed, layout, clean, hidden)
    return rows


def check_links(cfg, scores, arm, j, rec, report, hidden):
    if arm in ("Open", "Wide"):
        expected = list(range(24))
    elif arm == "Fixed":
        expected = cfg["fixed"][j]
    else:
        src = cfg["permutation"][j] if arm == "Shuffled" else j
        s = scores[src]["Raw" if arm == "Raw" else "Adjusted"]
        expected = sorted(sorted(range(24), key=lambda p: (-s[p], p))[:4])
        if not hidden and arm != "Shuffled":
            layout = cfg["layout"]
            profile = audit34.profiles(layout, j, expected, s)
            weak = layout[j if j % 2 == 0 else (j+1) % 8]
            profile["strictly_above"] = sum(
                p in expected and s[p] > s[weak] for p in layout[16:])
            assert report["profiles"][arm][j] == profile
    assert expected == rec["links"][j]


def check_case(args, *, through=128, challenger=None):
    key, e, report = args
    seed, visibility, condition, dose = key.split("-")
    hidden = visibility == "hidden"
    cfg = e["config"]
    check_config(seed, cfg)
    layout = cfg["layout"]
    rows = check_sensor(seed, layout, hidden, dose, e["training"], through=through)
    assert set(e["tests"]) == {"broken_fair", "broken_rhythm", "aligned_fair", "aligned_rhythm"}
    tests = {k: audit.audit_rows(seed, layout, seq, hidden, k) for k, seq in e["tests"].items()}
    noise = cfg["flips"] if condition == "flips" else [[] for _ in range(8)]
    scores = [audit.rank(rows, j, noise[j]) for j in range(8)]
    assert set(e["records"]) == set(report["stats"]) == set(audit.ARMS)
    counts, output = Counter(), {}
    fair = {}
    for arm in audit.ARMS:
        rec, stats = e["records"][arm], report["stats"][arm]
        width = 28 if arm == "Wide" else 2
        assert rec["scores"] == ([] if width == 28 else scores)
        assert len(rec["trace"]) == len(rec["links"]) == 8
        votes, messages = [], 0
        for j in range(8):
            check_links(cfg, scores, arm, j, rec, report, hidden)
            assert len(rec["trace"][j]) == 640
            result, calls = audit.audit_receiver(
                rec, stats, rows, j, noise[j], layout, width, hidden, challenger=challenger)
            votes.append(result)
            messages += calls
        assert messages == stats["messages"] == (36864 if width == 28 else 10240)
        counts["messages"] += messages
        for stage, lo, hi in [("calibration", 0, 128), ("acquire", 128, 384), ("broken", 384, 640)]:
            audit.check_totals(stats[stage], [v for history in votes for v in history[lo:hi]])
            counts["live"] += (hi-lo)*8
        output[arm] = [v for history in votes for v in history[384:]]
        for label, t in [("before", "384"), ("after", "640")]:
            for name, examples in tests.items():
                samples = [audit.score(s, r, j) for j, s in enumerate(rec["snapshots"][t])
                           for r in examples]
                audit.check_totals(stats["probes"][label][name], samples)
                counts["frozen"] += len(samples)
                if (t, name) == ("640", "broken_fair"):
                    fair[arm] = [sum(x[0] for x in samples[j*256:(j+1)*256]) for j in range(8)]
    assert fair == report["fair"]
    if hidden:
        assert not report["checks"] and "profiles" not in report and "rescued" not in report
        return counts, None

    accepted, checks = {}, {}
    a = "Adjusted"
    for arm in audit.ARMS[1:]:
        common = [(x[0], y[0]) for x, y in zip(output[a], output[arm], strict=True)
                  if not x[1] and not y[1]]
        x, y = map(sum, zip(*common))
        live = sum(v[0] for v in output[a]) < sum(v[0] for v in output[arm])
        final = sum(fair[a]) < sum(fair[arm])
        checks[arm] = dict(strict_n=len(common), adjusted=x, control=y,
                           strict=x < y, stream=live, fair=final)
        accepted[arm] = x < y and live and final
    assert checks == report["checks"]

    # Count ID-independent rescue directly from scores and sender sets.
    rescued = []
    totals = Counter()
    for j in range(8):
        indices = (j, (j+1) % 8)
        weak, strong = sorted(indices, key=lambda i: i % 2)
        expected = {layout[i+offset] for i in indices for offset in (0, 8)}
        strong_ids = {layout[strong], layout[8+strong]}
        decoys = {p for p in layout[16:] if scores[j]["Raw"][p] > scores[j]["Raw"][layout[weak]]}
        correct, raw = [set(e["records"][k]["links"][j]) for k in (a, "Raw")]
        for k, group in [(a, correct), ("Raw", raw)]:
            totals[k] += int({layout[i] for i in indices} <= group)
        separating = all(scores[j][a][i] > scores[j][a][p] for i in expected
                         for p in range(24) if p not in expected)
        rescue = (correct == expected and separating and
                  strong_ids <= raw and (raw-strong_ids) <= decoys)
        rescued.append(rescue)
        if rescue:
            totals["n"] += 1
            for k in (a, "Raw"):
                totals[k+"_fair"] += fair[k][j]
                totals[k+"_live"] += sum(v[0] for v in output[k][256*j:256*(j+1)])
    assert rescued == report["rescued"]
    return counts, (accepted, totals)


def check(folder, out, jobs):
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    hashes = dict(line.split()[::-1] for line in (out/"SHA256SUMS").read_text().splitlines())
    assert set(hashes) == {"summary.json", "evidence.json", "comparison.html", "cpu.json"}
    for name, h in hashes.items():
        assert sha256((out/name).read_bytes()).hexdigest() == h
    archive = json.loads((out/"evidence.json").read_text())
    report = json.loads((out/"summary.json").read_text())
    assert archive["pairs"] == list(map(list, audit.PAIRS))
    cases = archive["cases"]
    results = report["cases"]
    keys = sorted("-".join(parts) for parts in product(
        ("3201", "3202", "6101", "6102"), ("visible", "hidden"), ("clean", "flips"), "0124"))
    assert sorted(results) == sorted(cases) == keys
    originals = {}
    for name, digest in [("summary", "1fb6d45d50e28fa25eae7a66abc290201e7d08150312a8f797e7aaa73814b8ce"),
                         ("evidence", "2a1b6d63cccc710c3992391a74ec55b058db7dbdfb43965166c496274f34d60f")]:
        blob = (folder/(name+".json")).read_bytes()
        assert sha256(blob).hexdigest() == digest == report["reference"][name]
        originals[name] = json.loads(blob)["cases"]
    for old, rec in originals["evidence"].items():
        assert rec == cases[old+"-0"]
        for key in ("stats", "checks"):
            assert originals["summary"][old][key] == results[old+"-0"][key]

    counts, saved, total = Counter(), Counter(), Counter()
    passed = dict.fromkeys(audit.ARMS[1:], True)
    changes = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        trials = pool.map(check_case, ((k, cases[k], results[k]) for k in keys))
        for key, (n, data) in zip(keys, trials, strict=True):
            counts.update(n)
            if "-visible-" not in key or not key.endswith("-2"):
                continue
            gates, terms = data
            for k, v in gates.items():
                passed[k] &= v
            saved[key[:4]] += terms["n"]
            total.update(terms)
            changes.append(terms["Adjusted"]-terms["Raw"])
    live = [total["Adjusted_live"], total["Raw_live"]]
    fair = [total["Adjusted_fair"], total["Raw_fair"]]
    positive = sum(changes) > 0 and min(changes) >= 0
    advantage = positive and all(saved.values()) and live[0] < live[1] and fair[0] < fair[1] and passed["Raw"]
    assert dict(gates=passed, rescued=dict(saved), extra_intact=sum(changes),
                no_reversal=min(changes) >= 0, live=live, fair=fair, advantage=advantage) == report["decision"]
    print("Reconstructed", len(keys), "trials,", dict(counts))
    print("Matched C34 cases", len(originals["evidence"]), "primary decision", report["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    check(args.base, args.out, args.jobs)
