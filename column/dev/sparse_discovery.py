"""Column 24. Compare two budgets for online discovery from a binary reward."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import find_cue as puzzle


CUES = puzzle.CUES[::-1]
PAIRS = tuple(f"{a+1}{b+1}" for a, b in reversed(puzzle.PAIRS))
AXES = {p: tuple(int(i)-1 for i in p) for p in PAIRS}
POLICIES = ("challenge", "greedy")
CHECKS = (128, 512, 1280, 1288, 1312, 1408, 1792)
SHIFT = 1280


class Receiver:
    def __init__(self):
        self.table = [None]*4
        self.seen = 0
        self.retired = None

    def priority(self):
        return 4-self.table.count(None), self.seen

    def teach(self, symbol, y):
        if self.retired:
            raise ValueError("Retired receivers cannot learn")
        self.seen += 1
        previous = self.table[symbol]
        if previous is not None and previous != y:
            self.retired = "conflict"
        else:
            self.table[symbol] = y
            if None not in self.table:
                a, b, c, d = self.table
                if (a, b) == (c, d) or (a, c) == (b, d):
                    self.retired = "partial"

    def entries(self):
        return "".join("." if x is None else str(x) for x in self.table)


class Bank:
    def __init__(self):
        self.receivers = {p: Receiver() for p in PAIRS}
        self.live = list(PAIRS)
        self.lead = PAIRS[0]
        self.vote = 0

    def complete(self):
        return self.lead is not None and None not in self.receivers[self.lead].table

    def query(self, row, limit):
        order = sorted((p for p in self.live if p != self.lead),
                       key=lambda p: self.receivers[p].seen)
        active = [self.lead, *order[:limit-1]] if self.lead else []
        return [(pair, puzzle.patch(AXES[pair], row)) for pair in active]

    def predict(self, messages):
        if messages:
            pair, symbol = messages[0]
            y = self.receivers[pair].table[symbol]
            if y is not None:
                return y
        return int(self.vote > 0)

    def update(self, messages, y):
        self.vote += 2*y-1
        for pair, symbol in messages:
            receiver = self.receivers[pair]
            receiver.teach(symbol, y)
            if receiver.retired:
                self.live.remove(pair)
        self.lead = max(self.live, key=lambda p: self.receivers[p].priority(), default=None)

    def snapshot(self):
        return dict(pair=self.lead, vote=self.vote, remaining=len(self.live),
                    table=self.receivers[self.lead].entries() if self.lead else "....")


class Learner:
    """Only predict(stream, visible_bits) and feedback(correct) change the learner."""

    def __init__(self, policy):
        if policy not in POLICIES:
            raise ValueError("Unknown allocation")
        self.policy = policy
        self.banks = {cue: (Bank(), Bank()) for cue in CUES}
        self.next = 0
        self.pending = None

    def priority(self, cue):
        banks = self.banks[cue]
        return sum(bool(b.live) for b in banks), sum(b.complete() for b in banks)

    def leader(self):
        return max(CUES, key=self.priority)

    def alternatives(self):
        return [cue for cue in CUES if any(b.live for b in self.banks[cue])]

    def recruit(self, leader):
        if self.policy == "challenge":
            for _ in CUES:
                other = CUES[self.next]
                self.next = (self.next+1) % len(CUES)
                if other != leader and any(b.live for b in self.banks[other]):
                    return [leader, other]
        return [leader]

    def predict(self, stream, row):
        if self.pending is not None:
            raise ValueError("Missing feedback")
        if len(row) != 6 or any(x not in (0, 1) for x in row):
            raise ValueError("Only six visible bits")
        calls = []
        limit = 4 if self.policy == "challenge" else 8
        for cue in self.recruit(self.leader()):
            side = puzzle.direction(stream, cue)
            bank = self.banks[cue][side]
            calls.append((cue, side, bank.query(row, limit)))
        cue, side, messages = calls[0]
        guess = self.banks[cue][side].predict(messages)
        self.pending = (guess, calls)
        return guess

    def feedback(self, correct):
        if self.pending is None or type(correct) is not int or correct not in (0, 1):
            raise ValueError("One bit per prediction")
        guess, calls = self.pending
        y = guess if correct else 1-guess
        for cue, side, messages in calls:
            self.banks[cue][side].update(messages, y)
        self.pending = None

    def cells(self):
        return {cue: [[bank.vote, [[r.seen, r.entries(), r.retired]
                                   for r in bank.receivers.values()]] for bank in banks]
                for cue, banks in self.banks.items()}


# The assessment below reads copies or completed states. No test enters learning.
def solved(net, hidden):
    if net.leader() != "AB":
        return False
    a, b = net.banks["AB"]
    first = not a.live if hidden else a.lead == "12" and a.complete()
    return first and b.lead == "34" and b.complete()


def read(bank, row):
    if bank["pair"]:
        value = bank["table"][puzzle.patch(AXES[bank["pair"]], row)]
        if value != ".":
            return int(value)
    return int(bank["vote"] > 0)


def audit(net, step, hidden):
    cue = net.leader()
    banks = [b.snapshot() for b in net.banks[cue]]
    rows = tuple(product((0, 1), repeat=6+int(hidden)))
    # Only the order comparator depends on the stream. No hidden bit enters read().
    answers = ["".join(str(read(bank, x[:6])) for x in rows) for bank in banks]
    trace, hits = [], [0, 0]
    for order in puzzle.ORDERS:
        side = puzzle.direction(puzzle.opening(order, puzzle.GAPS), cue)
        guess = answers[side]
        truth = "".join(str(puzzle.target(order, x, hidden)) for x in rows)
        hits[puzzle.direction(order, "AB")] += sum(a == b for a, b in zip(truth, guess))
        trace.append(guess)
    n = len(rows)*360
    possible = net.alternatives()
    unique = solved(net, hidden) and possible == ["AB"] and all(b["remaining"] <= 1 for b in banks)
    passed = unique and hits == [3*n//4 if hidden else n, n]
    return dict(step=step, cue=cue, possible=possible, banks=banks, hits=hits,
                per_direction=n, passed=passed), trace


def scenes(seed, case):
    for step, (order, gaps, bits) in enumerate(puzzle.scenes(seed), 1):
        if case == "alias" and step <= SHIFT:
            if puzzle.direction(order, "AB") != puzzle.direction(order, "EF"):
                order = order.translate(str.maketrans("EF", "FE"))
        yield order, gaps, bits


def train(seed, case, hidden, policy):
    net = Learner(policy)
    scenes_log, messages, tests, checkpoints = [], [], [], []
    leaders, replies, available, traffic = [], [], [], []
    last_miss, unique, banks_called = 0, None, 0
    for step, (order, gaps, row) in enumerate(scenes(seed, case), 1):
        prediction = net.predict(puzzle.opening(order, gaps), row[:6])
        _, calls = net.pending
        answer = puzzle.target(order, row, hidden)
        correct = int(prediction == answer)
        net.feedback(correct)

        scenes_log.append(order+"".join(map(str, (*gaps, *row, answer))))
        # Each record gives cue, side and triples (two 1-based cells, patch symbol).
        messages.append([cue+str(side)+"".join(p+str(z) for p, z in sent)
                         for cue, side, sent in calls])
        leaders.append(calls[0][0])
        replies.append(correct)
        traffic.append(sum(len(sent) for _, _, sent in calls))
        banks_called += len(calls)
        possible = net.alternatives()
        available.append(len(possible))
        if possible == ["AB"] and unique is None:
            unique = step
        if not solved(net, hidden):
            last_miss = step
        if step in CHECKS:
            stats, responses = audit(net, step, hidden)
            checkpoints.append(stats)
            tests.append(responses)

    reasons = [r.retired for banks in net.banks.values() for b in banks for r in b.receivers.values()]
    costs = dict(returns=len(replies), comparisons=banks_called, pairs=sum(traffic),
                 peak=max(traffic), conflicts=reasons.count("conflict"), partial=reasons.count("partial"))
    if costs["returns"] != CHECKS[-1] or costs["peak"] > 8 or costs["comparisons"] > 2*len(replies):
        raise ValueError("Invalid feedback or communication budget")
    stable = last_miss+1 if last_miss < len(replies) else None
    history = dict(leader="".join(leaders), feedback="".join(map(str, replies)),
                   traffic="".join(map(str, traffic)), possible="".join(format(x, "x") for x in available))
    record = dict(seed=seed, case=case, hidden=hidden, policy=policy, costs=costs,
                  switches=sum(x != y for x, y in zip(leaders, leaders[1:])),
                  errors=len(replies)-sum(replies), tail=replies[SHIFT:].count(0),
                  stable=stable, recovery=None if stable is None else max(0, stable-SHIFT),
                  unique=unique, at_shift=leaders[SHIFT], checkpoints=checkpoints,
                  passed=checkpoints[-1]["passed"], history=history)
    return record, dict(scenes=scenes_log, messages=messages, tests=tests, cells=net.cells())


def experiment():
    runs, evidence = [], []
    passed = {}
    faster = None
    for case in ("original", "alias"):
        block = []
        for seed, hidden, policy in product((0, 1), (False, True), POLICIES):
            record, trace = train(seed, case, hidden, policy)
            block.append(record)
            evidence.append(trace)
        runs.extend(block)
        passed[case] = all(r["passed"] for r in block if r["policy"] == "challenge")
        if case == "alias":
            faster = all(a["at_shift"] == b["at_shift"] == "EF" and a["recovery"] is not None
                         and (b["recovery"] is None or a["recovery"] < b["recovery"])
                         for a, b in zip(block[::2], block[1::2], strict=True))
        if not passed[case]:
            break
    return dict(runs=runs, passed=passed, faster=faster), evidence


def artifacts(summary, evidence):
    def encode(x):
        return json.dumps(x, separators=(",", ":"))
    payload = encode(summary)
    page = Path(__file__).with_name("sparse_discovery.html.in").read_text(encoding="utf-8")
    files = {"summary.json": (payload+"\n").encode(), "evidence.json": (encode(evidence)+"\n").encode(),
             "comparison.html": page.replace("__RESULTS__", payload).encode()}
    files["SHA256SUMS"] = "".join(f"{sha256(b).hexdigest()}  {k}\n" for k, b in files.items()).encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    out = parser.parse_args().out
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a new or empty folder")
    results, evidence = experiment()
    out.mkdir(exist_ok=True, parents=True)
    for name, blob in artifacts(results, evidence).items():
        (out/name).write_bytes(blob)
    for x in results["runs"]:
        print(x["case"], x["seed"], "hidden" if x["hidden"] else "visible", x["policy"],
              x["passed"], x["at_shift"], x["recovery"], x["tail"], x["costs"])
    print("Challenge", results["passed"], "strict recovery comparison", results["faster"])


if __name__ == "__main__":
    main()
