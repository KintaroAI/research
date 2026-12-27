"""Column 23. Select temporal and spatial pairs using single mixed outcomes."""

import argparse
import hashlib
from itertools import combinations, permutations, product
import json
from pathlib import Path
from random import Random

from cue_branches import majority

MARKERS = "ABCDEF"
CUES = tuple("".join(p) for p in combinations(MARKERS, 2))
PAIRS = tuple(combinations(range(6), 2))
FIT, RANK, VALIDATE = 1024, 256, 512
GAPS = (9, 15, 21, 27, 33)
GATES = ("split", "both")


def directions(stream):
    """A comparator latches the first of its two markers, ignoring blanks."""
    result = {}
    seen = set()
    for letter in stream:
        if letter == ".":
            continue
        if letter not in MARKERS or letter in seen:
            raise ValueError("One of each marker required")
        seen.add(letter)
        for cue in CUES:
            if letter in cue and cue not in result:
                result[cue] = int(letter == cue[1])
    if len(seen) != 6:
        raise ValueError("Missing marker")
    return result


def direction(stream, cue):
    for letter in stream:
        if letter in cue:
            return int(letter == cue[1])
    raise ValueError("Missing selected markers")


def patch(axes, row):
    if len(axes) == 1:
        return row[axes[0]]
    return 2*row[axes[0]] + row[axes[1]]


class Channel:
    """Exact dictionary for binary patches, equivalent to full-capacity Column 22."""

    def __init__(self, axes):
        self.axes = tuple(axes)
        self.symbols = [-1]*(1 << len(axes))
        self.votes = []
        self.pooled = 0
        self.rewards = []

    def forecast(self, row, fit):
        address = patch(self.axes, row)
        message = self.symbols[address]
        if message == -1:
            if not fit:
                raise ValueError("Unseen patch after fitting")
            message = self.symbols[address] = len(self.votes)
            self.votes.append(0)
        # Only the message reaches the receiver.
        return message, majority(self.votes[message], majority(self.pooled))

    def receive(self, message, correct, fit):
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError("Expected a single correctness bit")
        if fit:
            # The receiver can infer its target from its prediction and correctness.
            guess = majority(self.votes[message], majority(self.pooled))
            increment = 1 if guess == correct else -1
            self.votes[message] += increment
            self.pooled += increment
        else:
            self.rewards.append(str(correct))

    def snapshot(self):
        if -1 in self.symbols:
            raise ValueError("Incomplete dictionary")
        return dict(axes=self.axes, symbols=self.symbols.copy(), votes=self.votes.copy(),
                    pooled=self.pooled, fallback=majority(self.pooled),
                    table=[majority(v, majority(self.pooled)) for v in self.votes])


def forecast(model, row):
    return model["table"][model["symbols"][patch(model["axes"], row)]]


def leaders(scores):
    if not scores:
        raise ValueError("Missing candidates")
    top = max(scores)
    return [i for i, score in enumerate(scores) if score == top]


class Bank:
    def __init__(self, projections=True):
        self.full = [Channel(pair) for pair in PAIRS]
        self.small = [[Channel((a,)), Channel((b,))] for a, b in PAIRS] if projections else []
        self.all = self.full + [c for twin in self.small for c in twin]

    def nominate(self):
        rewards = ["".join(c.rewards) for c in self.full]
        scores = [r.count("1") for r in rewards]
        tied = leaders(scores)
        index = tied[0]
        models = [m.snapshot() for m in self.full]
        projections = [[m.snapshot() for m in pair] for pair in self.small]
        best = dict(trials=len(rewards[0]), scores=scores, tied=tied, winner=models[index],
                    projections=projections[index] if projections else [])
        return best, dict(models=models, projections=projections, rewards=rewards)


class Competition:
    """All 15 order comparators have equal access to all six visible cells."""

    def __init__(self):
        self.branches = {cue: [Bank(), Bank()] for cue in CUES}
        self.pooled = Bank(False)
        self.messages = [0, 0]

    def query(self, stream, row, fit):
        if len(row) != 6:
            raise ValueError("Only six visible cells")
        active = directions(stream)
        pending = []
        for bank in [self.pooled]+[self.branches[k][active[k]] for k in CUES]:
            for channel in bank.all if fit else bank.full:
                message, prediction = channel.forecast(row, fit)
                pending.append((channel, message, prediction))
                self.messages[len(channel.axes)-1] += 1
        return pending

    def nominate(self):
        pooled, pooled_trace = self.pooled.nominate()
        tables, traces, scores = {}, {}, []
        for cue, banks in self.branches.items():
            slots, evidence = zip(*(b.nominate() for b in banks))
            tables[cue] = slots
            traces[cue] = evidence
            scores.append(sum(max(s["scores"]) for s in slots))
        tied = leaders(scores)
        proposal = dict(cue=CUES[tied[0]], tied=[CUES[k] for k in tied], scores=scores,
                        banks=tables, pooled=pooled)
        return proposal, dict(banks=traces, pooled=pooled_trace)


def validation_query(proposal, stream, row):
    if len(row) != 6:
        raise ValueError("Only six visible cells")
    cue = proposal["cue"]
    side = direction(stream, cue)
    bank = proposal["banks"][cue][side]
    models = [bank["winner"], *bank["projections"], proposal["pooled"]["winner"]]
    return side, [forecast(m, row) for m in models]


def decision(feedback):
    if len(feedback) != VALIDATE:
        raise ValueError("Missing validation scenes")
    final, gain = [], 0
    for side in (0, 1):
        subset = [bits for index, bits in feedback if index == side]
        pair, one, two, pooled = (sum(column) for column in zip(*subset, strict=True))
        gain += pair-pooled
        final.append(dict(n=len(subset), pair=pair, left=one, right=two, pooled=pooled,
                          complete=pair-max(one, two) >= 4))
    return dict(gain=gain, split=gain >= 4, branches=final)


def deployed(proposal, gate, stream, row):
    if len(row) != 6:
        raise ValueError("Only six visible cells")
    if not gate["split"]:
        answer = forecast(proposal["pooled"]["winner"], row)
        return answer, answer
    cue = proposal["cue"]
    i = direction(stream, cue)
    model = proposal["banks"][cue][i]["winner"]
    prediction = forecast(model, row)
    return prediction, prediction if gate["branches"][i]["complete"] else model["fallback"]


# Only the simulator and the final audit know the two rules and the hidden bit.
ORDERS = tuple("".join(p) for p in permutations(MARKERS))
MENUS = {(ab, ef): tuple(p for p in ORDERS if (p.index("A") > p.index("B")) == ab
                         and (p.index("E") > p.index("F")) == ef)
         for ab, ef in product((0, 1), repeat=2)}


def scenes(seed):
    rng = Random(seed)
    for i in range(FIT+RANK+VALIDATE):
        if i < FIT+RANK:
            ab = rng.randrange(2)
            ef = ab ^ int(rng.randrange(8) == 0)
            order = rng.choice(MENUS[ab, ef])
        else:
            order = rng.choice(ORDERS)
        gaps = tuple(rng.randrange(5) for _ in range(5))
        row = tuple(rng.randrange(2) for _ in range(7))
        yield order, gaps, row


def opening(order, gaps):
    return order[0]+"".join("."*n+v for n, v in zip(gaps, order[1:], strict=True))


def target(order, row, hidden):
    if order.index("A") < order.index("B"):
        return row[0] & row[6 if hidden else 1]
    return 1-(row[2] & row[3])


def train(seed, hidden):
    model = Competition()
    trace, validation = [], []
    for i, (order, gaps, row) in enumerate(scenes(seed)):
        stream = opening(order, gaps)
        if i < FIT+RANK:
            fit = i < FIT
            pending = model.query(stream, row[:6], fit)
            y = target(order, row, hidden)
            for channel, symbol, prediction in pending:
                channel.receive(symbol, int(prediction == y), fit)
        else:
            if i == FIT+RANK:
                proposal, evidence = model.nominate()
            side, outputs = validation_query(proposal, stream, row[:6])
            y = target(order, row, hidden)
            validation.append((side, [int(x == y) for x in outputs]))
            model.messages[0] += 2
            model.messages[1] += 2
        trace.append(order+"".join(map(str, (*gaps, *row, y))))
    gate = decision(validation)
    single, pair = model.messages
    budget = dict(single=single, pair=pair, returns=single+pair, bits=single+2*pair)
    return (dict(seed=seed, hidden=hidden, proposal=proposal, gate=gate, messages=budget),
            dict(scenes=trace, validation=validation, **evidence))


def frozen(item):
    proposal, gate, hidden = item["proposal"], item["gate"], item["hidden"]
    rows = tuple(product((0, 1), repeat=6+int(hidden)))
    totals = {g: dict(counts=[0, 0], n=360*len(rows), flips=0, joint=0, different=0) for g in GATES}
    trace = {}
    for order in ORDERS:
        stream = opening(order, GAPS)
        answers = [deployed(proposal, gate, stream, row[:6]) for row in rows]
        targets = [target(order, row, hidden) for row in rows]
        branch = int(order.index("A") > order.index("B"))
        record = {"target": "".join(map(str, targets))}
        for k, name in enumerate(GATES):
            record[name] = "".join(str(a[k]) for a in answers)
            totals[name]["counts"][branch] += sum(p[k] == y for p, y in zip(answers, targets))
        trace[order] = record
    # Pair the two already recorded forecasts. Nothing new is sent to the model.
    for order, record in trace.items():
        if "AB" not in order:
            continue
        other = trace[order.replace("AB", "BA")]
        for g in GATES:
            for y, z, a, b in zip(record["target"], other["target"], record[g], other[g], strict=True):
                if y != z:
                    totals[g]["different"] += 1
                    totals[g]["flips"] += a != b
                    totals[g]["joint"] += (a, b) == (y, z)
    for g, result in totals.items():
        keep = [gate["split"] and (g == "split" or t["complete"]) for t in gate["branches"]]
        result["keep"] = keep
        actual = [list(slot["winner"]["axes"]) for slot in proposal["banks"][proposal["cue"]]]
        expected = [result["n"]*(3 if hidden else 4)//4, result["n"]]
        result["passed"] = (proposal["cue"] == "AB" and keep == [not hidden, True] and
                            actual[1] == [2, 3] and (hidden or actual[0] == [0, 1]) and
                            result["counts"] == expected)
    return totals, trace


def experiment():
    runs, audits = [], []
    for seed, hidden in product((0, 1), (False, True)):
        item, audit = train(seed, hidden)
        item["results"], audit["test"] = frozen(item)
        runs.append(item)
        audits.append(audit)
    return dict(runs=runs, passes={g: all(r["results"][g]["passed"] for r in runs) for g in GATES}), audits


def artifacts(summary, traces):
    template = Path(__file__).with_name("find_cue.html.in").read_text(encoding="utf-8")
    payload = json.dumps(summary, separators=(",", ":"))
    files = {"summary.json": (payload+"\n").encode(),
             "evidence.json": (json.dumps(traces, separators=(",", ":"))+"\n").encode(),
             "comparison.html": template.replace("__RESULTS__", payload).encode()}
    files["SHA256SUMS"] = "".join(f"{hashlib.sha256(b).hexdigest()}  {k}\n" for k,b in files.items()).encode()
    return files


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out", type=Path, required=True)
    out = args.parse_args().out
    summary, evidence = experiment()
    out.mkdir(parents=True, exist_ok=True)
    for filename, blob in artifacts(summary, evidence).items():
        (out/filename).write_bytes(blob)
    for row in summary["runs"]:
        print(row["seed"], "hidden" if row["hidden"] else "visible", row["proposal"]["cue"],
              row["gate"], row["results"])
    print("Passed every condition", summary["passes"])


if __name__ == "__main__":
    main()
