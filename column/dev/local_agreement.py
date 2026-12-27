"""Column 27. Equal-weight local agreement before the Column 26 spatial tie order."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import prod
from pathlib import Path

import short_duels as duels
from short_duels import prior, base


# c26 Duel [summary row, full evidence] in case, seed, hidden, dose order.
REFERENCES = (
    "31d3f76fe9c5cac2fccfa72682020c04ec1af8d6da6b74fb8982513cd2c00032",
    "ca282221e46382834a13185b0b884a2f12ef29862c9c16ac160c7ee423bdd654",
    "2f493f06fd5883421d69685eaa52d024bdcc2301eb12073ac260267eedddb70d",
    "6fe60e34d081ecc5e8a0279c82f38e20c3af1f628d46771c6445243fb0bb0ec5",
    "e54d66fbfed461db5da8d45830579cb3abade299cc20e2a99ac136db5a764085",
    "d28019bb32aa3098dc8cd8500de8b61f5ae8bbccb222ddbbf69d6c6f218e365c",
    "01541a9a45186aea4d9fd3b6c04aabdedfbf2f6826af8cd35e841f0bacf550a5",
    "0196a92836af62f1b3e68aa8c58339a522b691316441703a2d177b9204819307",
    "76db7867a086e669b98fe4a03c0be9dcace62e9bea6e11d830b9abf39240d701",
    "0ef149759d367d3cde459c333076c2e1be037ec0964e4eb7382ff6156779f24f",
    "e01e1666e7309b6d29a0419476221d6cd9044d62b11c55e2c6613781b52bdcfa",
    "9460a2fe6be2cdbb456e79a59c43efec35095617e5380fbbfa10c8f4b513a8b4",
    "a928e23e815b293e704d87cc7c57f7996acc6af1b4cd3cea7940dd8f4aaf5047",
    "3000b0ca49e6118591d30d47022f96ea3fe634cd823445dd7ea8a3726b00499b",
    "e8aa5dfe6bbb92b59e68193bbf28702db51682f4e3aee63c4e144a9259b5c227",
    "b0b62172f4fc2a765cb943a8fbf5c3aabd92f7c552c1097b01e60cf41747863d")


def score(counts):
    """One integer scale for all ten means, then one exact rational per receiver."""
    denoms = [2+a+b for a, b in counts]
    scale = prod(denoms)
    rows = [[(n+1)*(scale//d) for n in row] for d, row in zip(denoms, counts, strict=True)]
    best = max(sum(row[k] for row, k in zip(rows, f, strict=True)) for f in prior.FUNCTIONS)
    return Fraction(best, 4*scale)


class Local(prior.Votes):
    def __init__(self):
        super().__init__()
        self.value = Fraction(1, 2)
        self.evaluations = 0

    def teach(self, symbol, y):
        super().teach(symbol, y)
        if not self.retired:
            self.value = score(self.counts)
            self.evaluations += 1

    def priority(self):
        return (self.value, *super().priority())


def learner(method):
    if method not in ("duel", "agreement"):
        raise ValueError(method)
    net = duels.Learner("duel")
    if method == "agreement":
        for banks in net.banks.values():
            for bank in banks:
                bank.receivers = {key: Local() for key in base.PAIRS}
    return net


def inspect_bank(net, hidden):
    """Read-only diagnostic. Always use a fully visible direction."""
    bank = net.banks["AB"][int(hidden)]
    truth = "34" if hidden else "12"
    pairs = [p for p in base.PAIRS if p in bank.live or p == truth]
    return dict(lead=bank.lead, truth=truth, counts={
        p: [row.copy() for row in bank.receivers[p].counts] for p in pairs})


def selected_quality(net, hidden, side):
    bank = net.banks["AB"][side]
    expected = "34" if side else None if hidden else "12"
    wrong = bank.lead != expected
    incomplete = (expected is not None and bank.lead is None or bank.lead is not None and
                  tuple(bank.receivers[bank.lead].table) not in prior.FUNCTIONS)
    return int(wrong), int(incomplete)


def train(case, seed, hidden, dose, method):
    model = learner(method)
    bad = duels.flips(seed, dose)
    scenes, messages, checks, tests, traffic = [], [], [], [], []
    leaders, rivals, others, hits, replies, possible, events, marks = [], [], [], [], [], [], [], []
    dropped = {p: None for p in (["34"] if hidden else ["12", "34"])}
    stable = unique = collapse = retired = first = None
    ab_history, quality, snapshots = [], [], {}
    for t, (order, gaps, x) in enumerate(base.scenes(seed, case), 1):
        guess = model.predict(base.puzzle.opening(order, gaps), x[:6])
        calls = model.pending[1]
        leader, side = calls[0][:2]
        leaders.append(leader)
        others.append(calls[1][0] if len(calls) == 2 else "..")
        rivals.append("." if model.alternate is None else str(model.alternate))
        if leader == "AB":
            if t > base.SHIFT and first is None:
                first = t
                snapshots["first"] = inspect_bank(model, hidden)
            quality.append(selected_quality(model, hidden, side))
        true = base.puzzle.target(order, x, hidden)
        hits.append(int(guess == true))
        replies.append(hits[-1] ^ int(t in bad))
        event = model.feedback(replies[-1])

        events.append(event[0])
        marks.append(dict(model.selection.marks))
        scenes.append(order+"".join(map(str, (*gaps, *x, true))))
        messages.append([cue+str(d)+"".join(p+str(z) for p, z in sent) for cue, d, sent in calls])
        traffic.append(sum(len(sent) for _, _, sent in calls))
        active = model.alternatives()
        possible.append(format(len(active), "x"))
        if "EF" not in active and retired is None:
            retired = t
        if active == ["AB"] and unique is None:
            unique = t
        if not active and collapse is None:
            collapse = t
        stable = (stable or t) if prior.correct_structure(model, hidden) else None
        for pair in dropped:
            if dropped[pair] is None and model.banks["AB"][int(pair == "34")].receivers[pair].retired:
                dropped[pair] = t
        ab_history.append("".join(d.lead or ".." for d in model.banks["AB"]))
        if t == base.SHIFT:
            parents = [d.snapshot() for d in model.banks["AB"]]
            snapshots["shift"] = inspect_bank(model, hidden)
        if t in base.CHECKS:
            probe, table = base.audit(model, t, hidden)
            checks.append(probe)
            tests.append(table)

    trace = dict(scenes=scenes, messages=messages, tests=tests, cells=model.cells(), marks=marks,
                 counts={c: [[r.counts for r in b.receivers.values()] for b in banks]
                         for c, banks in model.banks.items()})
    history = dict(hits="".join(map(str, hits)), leader="".join(leaders), traffic="".join(map(str, traffic)),
                   feedback="".join(map(str, replies)), possible="".join(possible),
                   secondary="".join(others), alternate="".join(rivals), events="".join(events),
                   ab="".join(ab_history))
    costs = dict(returns=len(replies), comparisons=sum(map(len, messages)), pairs=sum(traffic),
                 peak=max(traffic), conflicts=0, partial=0,
                 votes=sum(15-len(b.live) for banks in model.banks.values() for b in banks))
    if costs["returns"] != 1792 or max(map(len, messages)) > 2 or costs["peak"] > 8:
        raise ValueError("Communication limit")
    row = dict(case=case, seed=seed, hidden=hidden, flips=sorted(bad), costs=costs,
               switches=sum(x != y for x, y in zip(leaders, leaders[1:])),
               errors=hits.count(0), tail=hits[base.SHIFT:].count(0), stable=stable,
               recovery=max(0, stable-base.SHIFT) if stable else None, unique=unique, collapse=collapse,
               lost=dropped, at_shift=leaders[base.SHIFT], checkpoints=checks,
               passed=checks[-1]["passed"], history=history,
               method=method, dose=dose, parents=parents, retired=retired, reference=None,
               promotions=events.count("p"),
               wrong_promotions=sum(e == "p" and c != "AB" for e, c in zip(events, others)), first_ab=first)
    if method == "duel" and dose != 36:
        ref = prior.parent_digest(row, trace)
        if ref != REFERENCES[8*int(case == "alias")+4*seed+2*int(hidden)+int(bool(dose))]:
            raise ValueError("Divergence from Column 26")
        row["reference"] = ref
    row["spatial"] = dict(snapshots=snapshots, predictions=len(quality),
                          wrong=sum(x for x, y in quality), incomplete=sum(y for x, y in quality),
                          evaluations=sum(getattr(r, "evaluations", 0) for banks in model.banks.values()
                                          for b in banks for r in b.receivers.values()))
    return row, trace


def compare(a, b):
    trial = duels.compare(a, b)
    required = b["case"] == "alias" and not b["hidden"] and b["dose"] == 0
    if required and trial["faster"] is False:
        trial["passed"] = False
    return trial


def experiment():
    runs, evidence, decisions, pairs = [], [], {}, []
    for name, cases, doses in (("original", ("original",), (0, 18)), ("shortcut", ("alias",), (0, 18)),
                               ("confirm", ("original", "alias"), (36,))):
        block, trials = [], []
        for args in product(cases, (0, 1), (False, True), doses):
            for method in ("duel", "agreement"):
                row, log = train(*args, method)
                block.append(row)
                evidence.append(log)
            trials.append(compare(*block[-2:]))
        runs.extend(block)
        pairs.extend(trials)
        decisions[name] = duels.gate(name, block, trials)
        if not decisions[name]["passed"]:
            break
    return dict(runs=runs, pairs=pairs, gates=decisions), evidence


def save(out, result, evidence):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use an empty folder")
    out.mkdir(parents=True, exist_ok=True)
    template = Path(__file__).with_name("local_agreement.html.in").read_text(encoding="utf-8")
    text = json.dumps(result, separators=(",", ":"))
    data = {"summary.json": text+"\n", "evidence.json": json.dumps(evidence, separators=(",", ":"))+"\n",
            "comparison.html": template.replace("__RESULTS__", text)}
    for name, body in data.items():
        (out/name).write_bytes(body.encode())
    sums = "".join(f"{sha256(body.encode()).hexdigest()}  {name}\n" for name, body in data.items())
    (out/"SHA256SUMS").write_text(sums)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results, evidence = experiment()
    save(args.out, results, evidence)
    for row in results["runs"]:
        print(row["case"], row["seed"], row["hidden"], row["dose"], row["method"], row["errors"],
              row["tail"], row["promotions"], row["at_shift"], row["recovery"], row["passed"])
    print(results["gates"])
