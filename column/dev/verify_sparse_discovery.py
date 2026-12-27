"""Rebuild c24 independently by filtering the possible Boolean functions."""

from collections import Counter
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from pathlib import Path
from random import Random
import sys


LETTERS = "ABCDEF"
TEMPORAL = ["".join(v) for v in combinations(LETTERS, 2)]
SPATIAL = ["".join(v) for v in combinations("123456", 2)]
ORDERS = ["".join(v) for v in permutations(LETTERS)]
STEPS = [128, 512, 1280, 1288, 1312, 1408, 1792]
FUNCTIONS = list(product("01", repeat=4))
BINARY = {i for i, f in enumerate(FUNCTIONS)
          if all(any(f[k] != f[k ^ m] for k in range(4)) for m in (1, 2))}
POSSIBLE = {(code, y): {i for i, f in enumerate(FUNCTIONS) if f[code] == y}
            for code in range(4) for y in "01"}


def check(condition, why):
    if not condition:
        raise ValueError(why)


def reverse(order, cue):
    return int(order.index(cue[0]) > order.index(cue[1]))


def target(order, bits, hidden):
    if reverse(order, "AB"):
        return str(int(bits[2:4] != "11"))
    return str(int(bits[0]+bits[6 if hidden else 1] == "11"))


def regenerate(raw, seed, hidden, case):
    check(len(raw) == 1792, "Wrong episode count")
    rng = Random(seed)
    bins = {(a, b): [p for p in ORDERS if (reverse(p, "AB"), reverse(p, "EF")) == (a, b)]
            for a, b in product(range(2), repeat=2)}
    for i, line in enumerate(raw):
        if i < 1280:
            a = rng.randint(0, 1)
            b = a if rng.randint(0, 7) else 1-a
            s = bins[a, b][rng.randint(0, 179)]
            if case == "alias" and a != b:
                u = list(s)
                j, k = u.index("E"), u.index("F")
                u[j], u[k] = u[k], u[j]
                s = "".join(u)
        else:
            s = ORDERS[rng.randint(0, 719)]
        gaps = "".join(str(rng.randint(0, 4)) for _ in range(5))
        bits = "".join(str(rng.randint(0, 1)) for _ in range(7))
        y = target(s, bits, hidden)
        check(line == s+gaps+bits+y, "Generator or simulator mismatch")
        yield s, bits[:6], y


def address(pair, bits):
    return int("".join(bits[int(i)-1] for i in pair), 2)


class Direction:
    def __init__(self):
        self.rows = {p: {} for p in SPATIAL}
        self.n = Counter()
        self.y = Counter()
        self.options = {p: set(range(16)) for p in SPATIAL}
        self.complete = False
        self.leader = max(SPATIAL)

    def compete(self):
        still = [p for p in SPATIAL if self.options[p] & BINARY]
        self.leader = max(still, key=lambda p: (len(self.rows[p]), self.n[p], p), default=None)
        self.complete = self.leader is not None and len(self.rows[self.leader]) == 4

    def choose(self, count):
        if self.leader is None:
            return []
        unused = [p for p in SPATIAL if self.options[p] & BINARY and p != self.leader]
        return [self.leader]+sorted(unused, key=lambda p: (self.n[p], -int(p)))[:count-1]

    def predict(self, bits):
        q = self.leader
        if q is not None:
            z = address(q, bits)
            if z in self.rows[q]:
                return self.rows[q][z]
        return str(int(self.y["1"] > self.y["0"]))

    def learn(self, selected, y):
        self.y[y] += 1
        for q, patch in selected:
            self.n[q] += 1
            self.rows[q].setdefault(patch, y)
            self.options[q] &= POSSIBLE[patch, y]
        self.compete()

    def status(self, p):
        table = "".join(self.rows[p].get(i, ".") for i in range(4))
        reason = None
        if not self.options[p]:
            reason = "conflict"
        elif not self.options[p] & BINARY:
            reason = "partial"
        return [self.n[p], table, reason]

    def export(self):
        return [self.y["1"]-self.y["0"], [self.status(p) for p in reversed(SPATIAL)]]

    def view(self):
        cells = self.export()
        x = self.leader
        return dict(pair=x, vote=cells[0], remaining=sum(t[2] is None for t in cells[1]),
                    table=self.status(x)[1] if x else "....")


def inspect(step, choice, alternatives, banks, hidden, trace):
    check(len(trace) == 720, "Missing permutations")
    rows = [format(i, "07b" if hidden else "06b") for i in range(128 if hidden else 64)]
    responses = ["".join(b.predict(x[:6]) for x in rows) for b in banks]
    targets = ["".join(target(s, x, hidden) for x in rows) for s in ("AB", "BA")]
    correct = [0, 0]
    for s, answer in zip(ORDERS, trace, strict=True):
        side = reverse(s, "AB")
        check(answer == responses[reverse(s, choice)], "Exhaustive responses")
        if hidden:
            check(answer[::2] == answer[1::2], "Hidden bit affected prediction")
        correct[side] += sum(t == y for t, y in zip(targets[side], answer, strict=True))
    a, b = [d.view() for d in banks]
    first = a["remaining"] == 0 if hidden else (
        a["remaining"] == 1 and a["pair"] == "12" and a["table"] == "0001")
    second = b["remaining"] == 1 and b["pair"] == "34" and b["table"] == "1110"
    exact = correct == ([34560, 46080] if hidden else [23040, 23040])
    return dict(step=step, cue=choice, possible=alternatives, banks=[a, b],
                hits=correct, per_direction=len(rows)*360,
                passed=choice == "AB" and alternatives == ["AB"] and first and second and exact)


def recount(seed, case, hidden, policy, evidence):
    banks = {c: [Direction(), Direction()] for c in TEMPORAL}
    def signals(c):
        return (sum(d.leader is not None for d in banks[c]), sum(d.complete for d in banks[c]), c)
    first = max(TEMPORAL)
    possible = TEMPORAL[::-1]
    last_challenger = "ZZ"
    leaders, traffic, active, rewards, remaining, good, checks = [], [], [], [], [], [], []
    unique = None
    check(len(evidence["tests"]) == len(STEPS), "Checkpoint count")
    rows = regenerate(evidence["scenes"], seed, hidden, case)
    for t, ((order, bits, y), log) in enumerate(zip(rows, evidence["messages"], strict=True), 1):
        selected = [first]
        other = [c for c in possible if c != first]
        if policy == "challenge" and other:
            last_challenger = max((c for c in other if c < last_challenger), default=max(other))
            selected.append(last_challenger)
        leaders.append(first)
        guess = banks[first][reverse(order, first)].predict(bits)
        rewards.append(str(int(guess == y)))
        n = 0
        for c, message in zip(selected, log, strict=True):
            i = reverse(order, c)
            d = banks[c][i]
            calls = [(p, address(p, bits)) for p in d.choose(8//(1+(policy == "challenge")))]
            code = c+str(i)+"".join(p+str(k) for p, k in calls)
            check(message == code, f"Wrong active cue, receiver or patch on scene {t}")
            n += len(calls)
            d.learn(calls, y)
        traffic.append(n)
        active.append(len(selected))
        first = max(TEMPORAL, key=signals)
        possible = [k for k in TEMPORAL[::-1] if signals(k)[0]]
        if possible == ["AB"] and unique is None:
            unique = t
        remaining.append(format(len(possible), "x"))
        a, b = banks["AB"]
        good.append(first == "AB" and b.complete and b.leader == "34" and
                    (a.leader is None if hidden else a.complete and a.leader == "12"))
        if t in STEPS:
            checks.append(inspect(t, first, possible, banks[first], hidden, evidence["tests"][len(checks)]))
    cells = {k: [d.export() for d in banks[k]] for k in TEMPORAL}
    check(cells == evidence["cells"], "Final receiver states")
    totals = Counter(c[2] for x in cells.values() for _, rows in x for c in rows)
    check(sum(totals.values()) == 450, "Receiver count")
    check(sum(t for x in cells.values() for _, rows in x for t, _, _ in rows) == sum(traffic),
          "Total receiver observations")
    check(len(rewards) == 1792 and max(traffic) <= 8 and sum(traffic) <= 14336, "Budget")
    costs = dict(returns=len(rewards), comparisons=sum(active), pairs=sum(traffic), peak=max(traffic),
                 conflicts=totals["conflict"], partial=totals["partial"])
    stable = len(good)+1
    while stable > 1 and good[stable-2]:
        stable -= 1
    if stable > len(good):
        stable = None
    history = dict(leader="".join(leaders), feedback="".join(rewards), possible="".join(remaining),
                   traffic="".join(map(str, traffic)))
    return dict(seed=seed, hidden=hidden, case=case, policy=policy, stable=stable, unique=unique,
                at_shift=leaders[1280], recovery=max(stable-1280, 0) if stable else None,
                errors=rewards.count("0"), tail=rewards[-512:].count("0"),
                switches=sum(leaders[i] != leaders[i-1] for i in range(1, 1792)),
                costs=costs, history=history, checkpoints=checks, passed=checks[-1]["passed"])


def verify(folder):
    files = ("summary.json", "evidence.json", "comparison.html")
    lines = [f"{sha256((folder/k).read_bytes()).hexdigest()}  {k}\n" for k in files]
    check("".join(lines) == (folder/"SHA256SUMS").read_text(), "Archive digest")
    summary, evidence, html = [(folder/k).read_text(encoding="utf-8") for k in files]
    tmpl = Path(__file__).with_name("sparse_discovery.html.in").read_text(encoding="utf-8")
    check(tmpl.count("__RESULTS__") == 1 and tmpl.replace("__RESULTS__", summary.strip()) == html,
          "Viewer differs from archive")
    summary, evidence = json.loads(summary), json.loads(evidence)
    check(len(BINARY) == 10, "Truth table count")
    runs = summary["runs"]
    check(len(runs) == len(evidence) and len(runs) in (8, 16), "Run count")
    for i, (item, raw) in enumerate(zip(runs, evidence, strict=True)):
        case = ("original", "alias")[i//8]
        seed, hidden, policy = (i//4)%2, bool((i//2)%2), ("challenge", "greedy")[i%2]
        actual = recount(seed, case, hidden, policy, raw)
        check(item == actual, f"Summary mismatch in run {i} at {[k for k in actual if item.get(k) != actual[k]]}")
        print(case, seed, "hidden" if hidden else "visible", policy,
              "pass", item["passed"], "recovery", item["recovery"], "unique", item["unique"])
    decisions = {"original": all(x["passed"] for x in runs[:8:2])}
    check((len(runs) == 16) == decisions["original"], "Incorrect early stop")
    faster = None
    if decisions["original"]:
        decisions["alias"] = all(x["passed"] for x in runs[8::2])
        faster = all(x["at_shift"] == "EF" for x in runs[8:])
        for i in range(8, 16, 2):
            a, b = runs[i]["recovery"], runs[i+1]["recovery"]
            faster &= a is not None and a < (513 if b is None else b)
    check(summary["passed"] == decisions and summary["faster"] == faster, "Incorrect final comparison")
    ntests = sum(len(STEPS)*720*(128 if r["hidden"] else 64) for r in runs)
    print("Verified", len(runs)*1792, "scenes,", len(runs)*450, "receiver states,",
          sum(r["costs"]["pairs"] for r in runs), "messages,", ntests, "audit answers and archive hashes.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
