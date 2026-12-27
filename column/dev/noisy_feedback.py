"""Column 25. Keep sparse discovery fixed and replace immediate retirement by votes."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random

import sparse_discovery as base

# SHA256 of sorted compact JSON [summary row, evidence row] for each clean
# Challenge run of c/00024, in seed then visibility order.
REFERENCE = {
    "original": (
        "f1623cb75d88c384c756508caf4b2b6c331886d2967fb7f28ac3f35873fc3917",
        "2408329dcba83ab899a156a92ea1c71081fd2c989bd7d25aadbd5611513e50bf",
        "fede96abac9fed0f7fa0ec4af7ca49ef1a2d10b1ccc28b3a47a4c0d9017a4dc4",
        "a9f73c0eb30f0266d98f84ea6aed71a31c1182ae1e252a8aad9beefd00aec18b"),
    "alias": (
        "aba2628656a8c6ec3fc3b34e163767b50fc6e6bb6495a24a4d2cc705c43d829e",
        "95d1b936b06e3f5549883f94302f4d8bb39881e38c68b02a90e308e7a11fae71",
        "5112e3e4f2d6d4e8f79235d62606f34681d882f23c4c9acbf7a5b86a387efa4a",
        "33bd226b753b79bcbdfea3bf7bf9d9060f1a6dad8ce4e63899fee556127cad6a")}
METHODS = ("immediate", "votes")
FUNCTIONS = {f for f in product((0, 1), repeat=4)
             if f[:2] != f[2:] and f[::2] != f[1::2]}


class Votes(base.Receiver):
    """Only eight counts are needed to evaluate any four-entry truth table."""

    def __init__(self):
        super().__init__()
        self.counts = [[0, 0] for _ in range(4)]

    def minimum(self):
        return min(sum(counts[1-y] for counts, y in zip(self.counts, f)) for f in FUNCTIONS)

    def teach(self, symbol, y):
        if self.retired:
            raise ValueError("Retired receiver")
        self.seen += 1
        self.counts[symbol][y] += 1
        a, b = self.counts[symbol]
        self.table[symbol] = None if a == b else int(b > a)
        if self.minimum() >= 3+self.seen//32:
            self.retired = "votes"


class VoteBank(base.Bank):
    def __init__(self):
        super().__init__()
        self.receivers = {p: Votes() for p in base.PAIRS}
        self.has_rule = False

    def complete(self):
        return self.has_rule

    def update(self, messages, y):
        super().update(messages, y)
        # Spatial priority still counts filled entries even for a partial rule.
        self.has_rule = any(tuple(self.receivers[p].table) in FUNCTIONS for p in self.live)


def learner(method):
    if method not in METHODS:
        raise ValueError(method)
    net = base.Learner("challenge")
    if method == "votes":
        net.banks = {c: (VoteBank(), VoteBank()) for c in base.CUES}
    return net


def corruptions(seed):
    return set(Random(25000+seed).sample(range(1, 1793), 18))


def correct_structure(net, hidden):
    if net.leader() != "AB":
        return False
    a, b = net.banks["AB"]
    first = not a.live if hidden else a.lead == "12" and a.receivers["12"].entries() == "0001"
    return first and b.lead == "34" and b.receivers["34"].entries() == "1110"


def parent_digest(record, trace):
    data = json.dumps([record, trace], sort_keys=True, separators=(",", ":"))
    return sha256(data.encode()).hexdigest()


def train(seed, case, hidden, method, noisy):
    net = learner(method)
    flips = corruptions(seed) if noisy else set()
    scenes, messages, tests, checks = [], [], [], []
    leaders, replies, hits, possible, traffic = [], [], [], [], []
    true_pairs = [(0, "12"), (1, "34")][int(hidden):]
    lost = {p: None for _, p in true_pairs}
    unique, collapse, last_miss = None, None, 0
    for t, (order, gaps, x) in enumerate(base.scenes(seed, case), 1):
        guess = net.predict(base.puzzle.opening(order, gaps), x[:6])
        _, calls = net.pending
        true = base.puzzle.target(order, x, hidden)
        hit = int(guess == true)
        feedback = hit ^ int(t in flips)
        net.feedback(feedback)

        # Record only after teaching. No correctness or noise information goes back.
        scenes.append(order+"".join(map(str, (*gaps, *x, true))))
        messages.append([cue+str(side)+"".join(p+str(z) for p, z in sent)
                         for cue, side, sent in calls])
        leaders.append(calls[0][0])
        hits.append(hit)
        replies.append(feedback)
        traffic.append(sum(len(sent) for _, _, sent in calls))
        alive = net.alternatives()
        possible.append(len(alive))
        if alive == ["AB"] and unique is None:
            unique = t
        if not alive and collapse is None:
            collapse = t
        if not correct_structure(net, hidden):
            last_miss = t
        for side, p in true_pairs:
            if lost[p] is None and net.banks["AB"][side].receivers[p].retired:
                lost[p] = t
        if t in base.CHECKS:
            state, test = base.audit(net, t, hidden)
            checks.append(state)
            tests.append(test)

    stable = last_miss+1 if last_miss < len(hits) else None
    recovery = max(0, stable-base.SHIFT) if stable else None
    reasons = [r.retired for banks in net.banks.values() for b in banks for r in b.receivers.values()]
    costs = dict(returns=len(replies), comparisons=sum(map(len, messages)), pairs=sum(traffic),
                 peak=max(traffic), conflicts=reasons.count("conflict"), partial=reasons.count("partial"))
    if costs["returns"] != 1792 or max(map(len, messages)) > 2 or costs["peak"] > 8:
        raise ValueError("Outside communication budget")
    history = dict(leader="".join(leaders), feedback="".join(map(str, replies)),
                   traffic="".join(map(str, traffic)), possible="".join(format(x, "x") for x in possible))
    record = dict(seed=seed, case=case, hidden=hidden, policy="challenge", costs=costs,
                  switches=sum(x != y for x, y in zip(leaders, leaders[1:])),
                  errors=hits.count(0), tail=hits[base.SHIFT:].count(0), stable=stable, recovery=recovery,
                  unique=unique, at_shift=leaders[base.SHIFT], checkpoints=checks,
                  passed=checks[-1]["passed"], history=history)
    trace = dict(scenes=scenes, messages=messages, tests=tests, cells=net.cells())
    reference = None
    if not noisy and method == "immediate":
        reference = parent_digest(record, trace)
        if reference != REFERENCE[case][2*seed+int(hidden)]:
            raise ValueError("Clean Immediate differs from c24")
    if method == "votes":
        trace["counts"] = {c: [[r.counts for r in d.receivers.values()] for d in pair]
                           for c, pair in net.banks.items()}
    record["history"]["hits"] = "".join(map(str, hits))
    costs["votes"] = reasons.count("votes")
    timed = case == "alias" and record["at_shift"] == "EF"
    on_time = recovery is not None and recovery <= 256 if timed else None
    record.update(method=method, noisy=noisy, flips=sorted(flips), lost=lost, collapse=collapse,
                  reference=reference, on_time=on_time, success=record["passed"] and on_time is not False)
    return record, trace


def experiment():
    records, traces, decisions = [], [], {}
    for case in ("original", "alias"):
        for seed, hidden, noisy, method in product((0, 1), (False, True), (False, True), METHODS):
            row, trace = train(seed, case, hidden, method, noisy)
            records.append(row)
            traces.append(trace)
        decisions[case] = all(r["success"] for r in records if r["case"] == case and r["method"] == "votes")
        if not decisions[case]:
            break
    return dict(runs=records, gates=decisions), traces


def viewer_samples(result, evidence):
    """Compress the two reference receivers' recorded observations for the viewer."""
    output = []
    for run, trace in zip(result["runs"], evidence, strict=True):
        streams = {"12": [], "34": []}
        for t, (row, events) in enumerate(zip(trace["scenes"], trace["messages"], strict=True), 1):
            y = int(row[-1]) ^ int(t in run["flips"])
            for pair, calls in streams.items():
                symbol = "."
                for event in events:
                    if event[:3] != ("AB0" if pair == "12" else "AB1"):
                        continue
                    for i in range(3, len(event), 3):
                        if event[i:i+2] == pair:
                            symbol = str(2*int(event[i+2])+y)
                calls.append(symbol)
        output.append({key: "".join(data) for key, data in streams.items()})
    return output


def write(out, result, evidence):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a new or empty folder")
    out.mkdir(parents=True, exist_ok=True)
    def encode(value):
        return json.dumps(value, separators=(",", ":"))+"\n"
    payload = encode(result)
    html = Path(__file__).with_name("noisy_feedback.html.in").read_text(encoding="utf-8")
    viewer = html.replace("__RESULTS__", payload.strip())
    data = {"summary.json": payload, "evidence.json": encode(evidence),
            "comparison.html": viewer.replace("__SAMPLES__", encode(viewer_samples(result, evidence)).strip())}
    for name, body in data.items():
        (out/name).write_bytes(body.encode())
    sums = "".join(f"{sha256(body.encode()).hexdigest()}  {name}\n" for name, body in data.items())
    (out/"SHA256SUMS").write_text(sums)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results, evidence = experiment()
    write(args.out, results, evidence)
    for row in results["runs"]:
        print(row["case"], row["seed"], "hidden" if row["hidden"] else "visible",
              "noise" if row["noisy"] else "clean", row["method"], "pass", row["success"],
              "errors", row["errors"], "deaths", row["lost"], "collapse", row["collapse"],
              "stable", row["stable"], "unique", row["unique"], "pairs", row["costs"]["pairs"])
    print("Votes gates", results["gates"])
