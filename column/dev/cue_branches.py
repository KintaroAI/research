"""c/00022. Local symbols, private receivers and an activity check before commitment."""

import argparse
from copy import deepcopy
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
from random import Random

from wall_credit import Gate

# Zero-based addresses internally. One-based in the report and page.
PAIRS = tuple(combinations(range(9), 2))
FIT, RANK, CHECK = 512, 128, 128
CREDIT = ("real", "shuffled")
RULES = ("constant", "activity")


def key(cues):
    order = cues.replace(".", "")
    if order not in ("AB", "BA"):
        raise ValueError("One of each marker required")
    return order


def activity(x, pair):
    """One training bit for the background comparison. Exclude both candidates."""
    a, b = pair
    return int(sum(x)-x[a]-x[b] >= 4)


def majority(vote, fallback=0):
    return int(vote > 0) if vote else fallback


def ranking(rewards):
    """Rank solely on bit streams. Preserve every tie for inspection."""
    if len(rewards) != len(PAIRS) or any(len(r) != RANK or set(r)-set("01") for r in rewards):
        raise ValueError("One equal-length binary feedback stream per pair")
    scores = [r.count("1") for r in rewards]
    best = max(scores)
    return [i for i, score in enumerate(scores) if score == best]


def decisions(hits, pooled, background):
    first = hits-pooled >= 4
    return dict(constant=first, activity=first and hits-background >= 4)


class Receiver:
    """The forecast can see only a symbol. Labels and background arrive afterward."""

    def __init__(self):
        self.votes = [0]*4
        self.pooled = 0
        self.bg = [0, 0]

    def predict(self, message):
        if type(message) is not int or message not in range(4):
            raise ValueError("A single four-valued symbol required")
        return majority(self.votes[message], majority(self.pooled))

    def update(self, message, background, actual):
        change = 2*actual - 1
        self.votes[message] += change
        self.pooled += change
        self.bg[background] += change


class Candidate:
    def __init__(self, pair):
        self.sender = Gate(4, pair)
        self.receiver = Receiver()
        self.symbols = {}
        self.fit = []
        self.rewards = []

    def observe(self, x, actual, fitting):
        symbol = self.sender.send(x, learn=fitting)
        guess = self.receiver.predict(symbol)
        reward = str(int(guess == actual))
        if fitting:
            self.receiver.update(symbol, activity(x, self.sender.axes), actual)
            self.fit.append(reward)
            a, b = self.sender.axes
            self.symbols[2*x[a]+x[b]] = symbol
        else:
            self.rewards.append(reward)

    def freeze(self):
        """A four-symbol channel can represent all four possible patches."""
        if len(self.symbols) != 4:
            raise ValueError("Not every patch occurred in fitting")
        receiver = self.receiver
        fallback = majority(receiver.pooled)
        return dict(pair=self.sender.axes, symbols=[self.symbols[p] for p in range(4)],
                    votes=receiver.votes.copy(), pooled=receiver.pooled, bg=receiver.bg.copy(),
                    table=[receiver.predict(i) for i in range(4)], fallback=fallback,
                    background=[majority(t, fallback) for t in receiver.bg])


def predict(frozen, x):
    i, j = frozen["pair"]
    message = frozen["symbols"][2*x[i]+x[j]]
    return frozen["table"][message]


class Branch:
    """Fit counters, rank on fresh rewards, validate once, then retire losing pairs."""

    def __init__(self):
        self.bank = [Candidate(pair) for pair in PAIRS]
        self.chosen = {}

    def nominate(self, permutation):
        if sorted(permutation) != list(range(len(PAIRS))):
            raise ValueError("Every reward stream must appear once")
        rewards = ["".join(c.rewards) for c in self.bank]
        frozen = [c.freeze() for c in self.bank]
        trace = dict(candidates=[dict(**f, fit="".join(c.fit), rank=r)
                                 for f, c, r in zip(frozen, self.bank, rewards, strict=True)],
                     shuffled=permutation)
        for name, mapping in (("real", range(len(PAIRS))), ("shuffled", permutation)):
            tied = ranking([rewards[i] for i in mapping])
            self.chosen[name] = dict(model=frozen[tied[0]], tied=tied,
                                     credit=rewards[mapping[tied[0]]].count("1"))
        self.bank = None
        return trace

    def validate(self, rows):
        evidence = {}
        for name, entry in self.chosen.items():
            model = entry["model"]
            trace = {k: [] for k in ("pair", "constant", "activity")}
            for x, actual in rows:
                guess = predict(model, x)
                bg = model["background"][activity(x, model["pair"])]
                for kind, value in zip(trace, (guess, model["fallback"], bg), strict=True):
                    trace[kind].append(str(int(value == actual)))
            evidence[name] = {k: "".join(v) for k, v in trace.items()}
            wins = {k: v.count("1") for k, v in evidence[name].items()}
            entry.update(wins=wins, keep=decisions(wins["pair"], wins["constant"], wins["activity"]))
        return evidence

    def forecast(self, x, credit, rule):
        chosen = self.chosen[credit]
        f = chosen["model"]
        return predict(f, x) if chosen["keep"][rule] else f["fallback"]


class Router:
    def __init__(self):
        self.branches = {}

    def learn(self, stream, permutation):
        # A stream is one lesson block. No rule, parent or rhythm labels.
        first = key(stream[0][0])
        if first in self.branches or len(stream) != FIT+RANK+CHECK:
            raise ValueError("Require a fresh, full block")
        branch = self.branches[first] = Branch()
        for i, (cues, x, actual) in enumerate(stream[:FIT+RANK]):
            if len(x) != 9 or self.branches[key(cues)] is not branch:
                raise ValueError("Wrong sender neighborhood or mixed lesson block")
            for candidate in branch.bank:
                candidate.observe(x, actual, i < FIT)
        evidence = branch.nominate(permutation)
        validation = []
        for cues, x, actual in stream[FIT+RANK:]:
            if len(x) != 9 or self.branches[key(cues)] is not branch:
                raise ValueError("Wrong sender neighborhood or mixed lesson block")
            validation.append((x, actual))
        evidence["validation"] = branch.validate(validation)
        return evidence

    def forecast(self, cues, x, credit, rule):
        if len(x) != 9:
            raise ValueError("Visible cells only")
        return self.branches[key(cues)].forecast(x, credit, rule)


# Below this point the simulator may inspect parents, hidden bits and outcomes.
def parents(order, hidden):
    if order == "AB":
        return (1, 4)
    return (9, 10) if hidden else (3, 7)


def target(order, hidden, row):
    a, b = parents(order, hidden)
    return (row[a] & row[b]) ^ int(order == "BA")


def markers(order, gap):
    return "." + order[0] + "."*gap + order[1] + "...."


def block(seed, position, order, hidden):
    rng = Random(f"22-scenes-{seed}-{position}")
    shuffle = Random(f"22-credit-{seed}-{position}")
    permutation = list(range(len(PAIRS)))
    shuffle.shuffle(permutation)
    stream, scenes = [], []
    for _ in range(FIT+RANK+CHECK):
        gap = rng.randrange(7)
        high = rng.randrange(2)
        row = tuple(int(rng.randrange(8) < 1+6*high) for _ in range(11))
        scenes.append(f"{gap}{high}"+"".join(map(str, row)))
        stream.append((markers(order, gap), row[:9], target(order, hidden, row)))
    return stream, permutation, scenes


def exam(router, order, hidden, swap=False):
    """Evaluate the same rows with the original or the other opening, with learning off."""
    outcomes = {c: {g: [] for g in RULES} for c in CREDIT}
    label = []
    for index, row in enumerate(product((0, 1), repeat=11)):
        cues = markers(order[::-1] if swap else order, 9+(index // 4) % 24)
        label.append(target(order, hidden, row))
        for credit, rule in product(CREDIT, RULES):
            outcomes[credit][rule].append(router.forecast(cues, row[:9], credit, rule))
    counts = {}
    for credit, rule in product(CREDIT, RULES):
        predictions = outcomes[credit][rule]
        counts.setdefault(credit, {})[rule] = sum(y == x for x, y in zip(label, predictions, strict=True))
        outcomes[credit][rule] = "".join(map(str, predictions))
    return counts, outcomes


def run(seed, hidden, first):
    router = Router()
    summary = dict(seed=seed, hidden=hidden, first=first, branches={})
    trace = {}
    for position, order in enumerate((first, first[::-1])):
        training, permutation, scenes = block(seed, position, order, hidden)
        trace[order] = router.learn(training, permutation)
        trace[order]["scenes"] = scenes
        if position == 0:
            snapshot = deepcopy(router.branches[first].chosen)
            summary["before"], trace[first]["before"] = exam(router, first, hidden)
    for order, branch in router.branches.items():
        summary["branches"][order] = dict(selected=branch.chosen,
                                        scores=[c["rank"].count("1") for c in trace[order]["candidates"]],
                                        shuffled=trace[order]["shuffled"])
        for k in ("after", "swap"):
            summary["branches"][order][k], trace[order][k] = exam(router, order, hidden, k == "swap")
    summary["stable"] = (snapshot == router.branches[first].chosen and
                         trace[first]["before"] == trace[first]["after"])
    passes = {}
    for credit, rule in product(CREDIT, RULES):
        ok = summary["stable"]
        for order, entry in summary["branches"].items():
            choice = entry["selected"][credit]
            kept = choice["keep"][rule]
            correct = entry["after"][credit][rule]
            if order == "BA" and hidden:
                ok &= not kept and correct == 1536
            else:
                ok &= kept and choice["model"]["pair"] == parents(order, hidden) and correct == 2048
        passes.setdefault(credit, {})[rule] = ok
    summary["passed"] = passes
    return summary, trace


def experiment():
    runs, evidence = zip(*(run(*args) for args in product((0, 1), (False, True), ("AB", "BA"))))
    passed = {c: {g: all(item["passed"][c][g] for item in runs) for g in RULES} for c in CREDIT}
    messages = (FIT+RANK)*len(PAIRS)+CHECK
    budget = dict(symbols=messages, rewards=messages, activity_bits=FIT*len(PAIRS)+CHECK)
    return dict(runs=runs, budget_per_branch=budget, passed=passed), evidence


def artifacts(summary, evidence):
    template = Path(__file__).with_name("cue_branches.html.in").read_text(encoding="utf-8")
    payload = json.dumps(summary, separators=(",", ":"))
    files = {"summary.json": (payload+"\n").encode(),
             "evidence.json": (json.dumps(evidence, separators=(",", ":"))+"\n").encode(),
             "comparison.html": template.replace("__RESULTS__", payload).encode()}
    files["SHA256SUMS"] = "".join(f"{hashlib.sha256(b).hexdigest()}  {k}\n" for k,b in files.items()).encode()
    return files


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    output = cli.parse_args().out
    summary, evidence = experiment()
    files = artifacts(summary, evidence)
    output.mkdir(exist_ok=True, parents=True)
    for name, contents in files.items():
        (output / name).write_bytes(contents)
    print("Pass across all eight curricula", summary["passed"])
    print("Per branch and credit assignment", summary["budget_per_branch"])


if __name__ == "__main__":
    main()
