"""Independent c25 replay. Keep ten error counters per candidate and update by sample."""

from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import sys

from verify_sparse_discovery import (TEMPORAL, SPATIAL, FUNCTIONS, BINARY, STEPS, Direction,
                                     check, inspect, regenerate, reverse, address)


class CounterBank(Direction):
    def __init__(self):
        super().__init__()
        self.errors = {p: {i: 0 for i in BINARY} for p in SPATIAL}
        self.ballots = {p: [Counter() for _ in range(4)] for p in SPATIAL}

    def status(self, p):
        n, table, reason = super().status(p)
        return [n, table, "votes" if reason else None]

    def learn(self, selected, y):
        self.y[y] += 1
        for p, z in selected:
            self.n[p] += 1
            counts = self.ballots[p][z]
            counts[y] += 1
            if counts["0"] == counts["1"]:
                self.rows[p].pop(z, None)
            else:
                self.rows[p][z] = counts.most_common(1)[0][0]
            for i in BINARY:
                self.errors[p][i] += int(FUNCTIONS[i][z] != y)
            # m >= 3 + floor(n/32) iff 32 * (m - 2) > n.
            if all(32*(e-2) > self.n[p] for e in self.errors[p].values()):
                self.options[p].clear()
        self.compete()
        self.complete = any(self.options[p] and self.status(p)[1] in LEGAL for p in SPATIAL)

    def totals(self):
        return [[[cell["0"], cell["1"]] for cell in self.ballots[p]] for p in reversed(SPATIAL)]


LEGAL = {"".join(FUNCTIONS[j]) for j in BINARY}


def check_run(seed, case, hidden, method, noisy, raw):
    flipped = sorted(t+1 for t in Random(25000+seed).sample(range(1792), 18)) if noisy else []
    cls = CounterBank if method == "votes" else Direction
    cells = {c: [cls(), cls()] for c in TEMPORAL}
    possible = TEMPORAL[::-1]
    leader, previous = possible[0], "ZZ"
    leaders, hits, feedback, amounts, possible_counts, probes = [], [], [], [], [], []
    lost = {"34": None} if hidden else {"12": None, "34": None}
    unique = collapse = stable = None
    check(len(raw["tests"]) == len(STEPS), "Checkpoint count")
    for t, (row, messages) in enumerate(zip(regenerate(raw["scenes"], seed, hidden, case),
                                            raw["messages"], strict=True), 1):
        order, x, y = row
        guess = cells[leader][reverse(order, leader)].predict(x)
        label = str(1-int(y)) if t in flipped else y
        hits.append(str(int(guess == y)))
        feedback.append(str(int(guess == label)))
        leaders.append(leader)
        order_of_use = [leader]
        spare = [c for c in possible if c != leader]
        if spare:
            previous = max((c for c in spare if c < previous), default=max(spare))
            order_of_use.append(previous)
        total = 0
        for cue, wire in zip(order_of_use, messages, strict=True):
            side = reverse(order, cue)
            bank = cells[cue][side]
            patch = [(p, address(p, x)) for p in bank.choose(4)]
            check(wire == cue+str(side)+"".join(p+str(z) for p, z in patch),
                  f"Wrong cue, side, patch or active receiver at scene {t}")
            total += len(patch)
            bank.learn(patch, label)
        amounts.append(total)
        rank = {c: (sum(b.leader is not None for b in pair), sum(b.complete for b in pair), c)
                for c, pair in cells.items()}
        leader = max(rank, key=rank.get)
        possible = sorted((c for c in rank if rank[c][0]), reverse=True)
        possible_counts.append(format(len(possible), "x"))
        if possible == ["AB"] and unique is None:
            unique = t
        if not possible and collapse is None:
            collapse = t
        a, b = cells["AB"]
        for p in lost:
            bank = a if p == "12" else b
            if lost[p] is None and bank.status(p)[2]:
                lost[p] = t
        left = a.leader is None if hidden else a.leader == "12" and a.status("12")[1] == "0001"
        if leader == "AB" and left and b.leader == "34" and b.status("34")[1] == "1110":
            stable = stable or t
        else:
            stable = None
        if t in STEPS:
            probes.append(inspect(t, leader, possible, cells[leader], hidden, raw["tests"][len(probes)]))

    exported = {c: [bank.export() for bank in pair] for c, pair in cells.items()}
    check(exported == raw["cells"], "Receiver histories")
    if method == "votes":
        check({c: [bank.totals() for bank in pair] for c, pair in cells.items()} == raw["counts"],
              "Vote counts")
    reasons = Counter(reason for v in exported.values() for _, rs in v for _, _, reason in rs)
    check(sum(reasons.values()) == 450 and sum(amounts) == sum(r[0] for pair in exported.values()
          for _, group in pair for r in group), "Final receiver count or message total")
    check(max(amounts) <= 8 and len(hits) == 1792, "Communication budget")
    costs = dict(returns=1792, pairs=sum(amounts), comparisons=sum(map(len, raw["messages"])),
                 peak=max(amounts), partial=reasons["partial"], conflicts=reasons["conflict"])
    history = dict(feedback="".join(feedback), leader="".join(leaders),
                   possible="".join(possible_counts), traffic="".join(map(str, amounts)))
    result = dict(case=case, seed=seed, hidden=hidden, policy="challenge", errors=hits.count("0"),
                  tail=hits[1280:].count("0"), stable=stable, recovery=max(stable-1280, 0) if stable else None,
                  switches=sum(leaders[j-1] != leaders[j] for j in range(1, 1792)),
                  costs=costs, checkpoints=probes, at_shift=leaders[1280], unique=unique, history=history,
                  passed=probes[-1]["passed"])
    reference = None
    if method == "immediate" and not noisy:
        ref = json.dumps([result, raw], sort_keys=True, separators=(",", ":"))
        reference = sha256(ref.encode()).hexdigest()
    costs["votes"] = reasons["votes"]
    history["hits"] = "".join(hits)
    timed = case == "alias" and probes[2]["cue"] == "EF"
    on_time = stable is not None and stable <= 1536 if timed else None
    return dict(**result, reference=reference, flips=flipped, lost=lost, collapse=collapse, noisy=noisy,
                method=method, on_time=on_time, success=result["passed"] and on_time is not False)


def recount(summary, evidence):
    conditions = list(product(("original", "alias"), (0, 1), (False, True),
                              (False, True), ("immediate", "votes")))
    runs = summary["runs"]
    check(len(runs) in (16, 32) and len(runs) == len(evidence), "Unexpected experiment count")
    for i, (item, raw) in enumerate(zip(runs, evidence, strict=True)):
        case, seed, hidden, noisy, method = conditions[i]
        actual = check_run(seed, case, hidden, method, noisy, raw)
        check(actual == item, f"Run {i}: differing fields {[k for k in actual if item.get(k) != actual[k]]}")
        print(*conditions[i], "passed", item["success"], "errors", item["errors"])
    gates = {"original": all(x["success"] for x in runs[1:16:2])}
    check(gates["original"] == (len(runs) == 32), "First gate")
    if gates["original"]:
        gates["alias"] = all(x["success"] for x in runs[17::2])
    check(gates == summary["gates"], "Wrong gate decision")
    print("Verified", len(runs)*1792, "scenes,", len(runs)*450, "receivers,",
          sum(r["costs"]["pairs"] for r in runs), "messages,",
          sum((64 << r["hidden"])*720*len(STEPS) for r in runs), "clean answers and both gate decisions.")


def verify(folder):
    files = ("summary.json", "evidence.json", "comparison.html")
    expected = "".join(f"{sha256((folder/k).read_bytes()).hexdigest()}  {k}\n" for k in files)
    check(expected == (folder/"SHA256SUMS").read_text(), "Archive checksums")
    result, evidence, page = [(folder/k).read_text(encoding="utf-8") for k in files]
    template = Path(__file__).with_name("noisy_feedback.html.in").read_text(encoding="utf-8")
    runs, traces = json.loads(result), json.loads(evidence)
    samples = []
    for item, raw in zip(runs["runs"], traces, strict=True):
        lines = {"12": ["."]*1792, "34": ["."]*1792}
        h = item["history"]
        for t, (wire, scene) in enumerate(zip(raw["messages"], raw["scenes"], strict=True)):
            pair = "34" if reverse(scene, "AB") else "12"
            for event in wire:
                if event.startswith("AB") and pair in [event[i:i+2] for i in range(3, len(event), 3)]:
                    valid = h["hits"][t] == h["feedback"][t]
                    y = int(scene[-1]) if valid else int(scene[-1] == "0")
                    lines[pair][t] = str(address(pair, scene[11:17])*2+y)
        samples.append({k: "".join(v) for k, v in lines.items()})
    expected = template.replace("__RESULTS__", result.strip())
    check(template.count("__RESULTS__") == template.count("__SAMPLES__") == 1 and
          expected.replace("__SAMPLES__", json.dumps(samples, separators=(",", ":"))) == page,
          "Viewer mismatch")
    recount(runs, traces)


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
