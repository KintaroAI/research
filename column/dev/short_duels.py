"""Column 26. Use recent paired predictions to settle ties between viable cues."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random

import noisy_feedback as prior
from noisy_feedback import base


# c25 Votes row (excluding method, noisy, on_time, success, reference and policy)
# and full evidence, hashed together with noisy_feedback.parent_digest.
REFERENCES = (
    "11d787dd77040fd2a9cd245723bf9b2ed15b56f658d00c12cc4c26023396d649",
    "65d1872bc67f5a251538b28b631fd8a88d8aee77493de3f3501365a7e5ebcc07",
    "fc156310d6f4757bb126df826b3e51a0893e8784c5cbd1a1289ccfe3174a050c",
    "ef572b349efb4d747702f79eeecb44452d2dcd3ba4d77b6f25bf04b9d49e670f",
    "b21334233da3215d1e3a157dbd2e643c3a33867417693408a714198a2ff1096e",
    "f1cc0603643bf02587c72d885ca4d6943a7b78efb17d5c553fec0fc8569868b1",
    "c5ada0fcf0faa9ceec2fa913d5250ce6e12f53096d4082a4b6c3d5c7563813a9",
    "39353696a731b31247cbe28d98256272ce6c73bc6dd319838ce424d665ba974f",
    "3cf1497ddbb7c8b8b8e7609592539fa8e2ad0a958ec718ee00706c1ee7bc4e44",
    "43a58cd7694bedea6dbd4ed56090a748b3f828e7d16110e817e52d3fdaef2424",
    "21d50b5a9352c645c5628743210c9a6ed8e32d8e109f7b32fef3c4496778a86a",
    "f3c6591a5cebaf2d1f2383472c80f9d2d9bcb0f6745a7c589cc25a8884cc239f",
    "3c4a1e8daed5bcd1a4ce5cf36551d811f6da5b14b5714a42921676b416de55ba",
    "2838275c0328e553f198ae0518fa249925638aa269844fb9bde8b8a6016dc511",
    "3a7140d0d025692e7ff176014e6e601666341cc1150ec25e8115eccb555442ed",
    "d2db27fbd7afed96d5ba3a30037506f9536e6d487f8b4906ced8fd993be36c41")


def flips(seed, dose):
    if dose not in (0, 18, 36):
        raise ValueError("Unsupported number of flips")
    bad = prior.corruptions(seed) if dose else set()
    if dose == 36:
        rest = sorted(set(range(1, 1793))-bad)
        bad.update(Random(26000+seed).sample(rest, 18))
    return bad


class Selector:
    """Current cue, current rank ties, and at most one winning time for each challenger."""

    def __init__(self, top, duel):
        self.duel = duel
        self.top = set(top)
        self.first = max(self.top)
        self.t = 0
        self.marks = {}

    def update(self, new_top, challenger, disagree, correct):
        self.t += 1
        before = self.top
        self.top = set(new_top)
        if not self.duel or self.first not in self.top:
            self.marks.clear()
            self.first = max(self.top)
            return "rank"
        self.marks = {cue: t for cue, t in self.marks.items()
                      if self.t-t <= 64 and cue in self.top}
        if challenger not in self.top or challenger not in before or not disagree:
            return "hold"
        if correct:
            self.marks.pop(challenger, None)
            return "loss"
        if challenger not in self.marks:
            self.marks[challenger] = self.t
            return "win"
        self.first = challenger
        self.marks.clear()
        return "promote"


class Learner(base.Learner):
    def __init__(self, method):
        if method not in ("votes", "duel"):
            raise ValueError("Unknown tie policy")
        super().__init__("challenge")
        self.banks = {c: (prior.VoteBank(), prior.VoteBank()) for c in base.CUES}
        self.selection = Selector(self.top(), method == "duel")
        self.alternate = None

    def top(self):
        ranks = {c: self.priority(c) for c in base.CUES}
        best = max(ranks.values())
        return {c for c, r in ranks.items() if r == best}

    def leader(self):
        return self.selection.first

    def predict(self, stream, row):
        choice = super().predict(stream, row)
        calls = self.pending[1]
        self.alternate = None
        if len(calls) == 2:
            c, d, msgs = calls[1]
            self.alternate = self.banks[c][d].predict(msgs)
        return choice

    def feedback(self, correct):
        challenger = None
        if self.alternate is not None:
            challenger = self.pending[1][1][0]
        disagree = challenger is not None and self.pending[0] != self.alternate
        super().feedback(correct)
        self.alternate = None
        return self.selection.update(self.top(), challenger, disagree, correct)


def train(case, seed, hidden, dose, method):
    model = Learner(method)
    bad = flips(seed, dose)
    scenes, messages, checks, tests, traffic = [], [], [], [], []
    leaders, challengers, hits, replies, rivals, possible, events, marks = [], [], [], [], [], [], [], []
    dropped = {p: None for p in (["34"] if hidden else ["12", "34"])}
    stable = unique = collapse = retired = None
    ab_history = []
    for t, (order, gaps, x) in enumerate(base.scenes(seed, case), 1):
        guess = model.predict(base.puzzle.opening(order, gaps), x[:6])
        calls = model.pending[1]
        leaders.append(calls[0][0])
        challengers.append(calls[1][0] if len(calls) == 2 else "..")
        rivals.append("." if model.alternate is None else str(model.alternate))
        true = base.puzzle.target(order, x, hidden)
        hits.append(int(guess == true))
        replies.append(hits[-1] ^ int(t in bad))
        event = model.feedback(replies[-1])

        # Read-only instrumentation after the update.
        events.append(event[0])
        marks.append(dict(model.selection.marks))
        scenes.append(order+"".join(map(str, (*gaps, *x, true))))
        messages.append([cue+str(side)+"".join(p+str(z) for p, z in sent)
                         for cue, side, sent in calls])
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
        if t in base.CHECKS:
            probe, table = base.audit(model, t, hidden)
            checks.append(probe)
            tests.append(table)

    trace = dict(scenes=scenes, messages=messages, tests=tests, cells=model.cells(),
                 counts={c: [[r.counts for r in b.receivers.values()] for b in banks]
                         for c, banks in model.banks.items()})
    history = dict(hits="".join(map(str, hits)), leader="".join(leaders), traffic="".join(map(str, traffic)),
                   feedback="".join(map(str, replies)), possible="".join(possible))
    costs = dict(returns=len(replies), comparisons=sum(map(len, messages)), pairs=sum(traffic),
                 peak=max(traffic), conflicts=0, partial=0,
                 votes=sum(15-len(b.live) for banks in model.banks.values() for b in banks))
    if costs["returns"] != 1792 or max(map(len, messages)) > 2 or costs["peak"] > 8:
        raise ValueError("Communication limit")
    record = dict(case=case, seed=seed, hidden=hidden, flips=sorted(bad), costs=costs,
                  switches=sum(x != y for x, y in zip(leaders, leaders[1:])),
                  errors=hits.count(0), tail=hits[base.SHIFT:].count(0), stable=stable,
                  recovery=max(0, stable-base.SHIFT) if stable else None, unique=unique, collapse=collapse,
                  lost=dropped, at_shift=leaders[base.SHIFT], checkpoints=checks,
                  passed=checks[-1]["passed"], history=history)
    reference = None
    if method == "votes" and dose != 36:
        reference = prior.parent_digest(record, trace)
        if reference != REFERENCES[8*int(case == "alias")+4*seed+2*int(hidden)+int(bool(dose))]:
            raise ValueError("Divergence from Column 25")
    trace["marks"] = marks
    history.update(secondary="".join(challengers), alternate="".join(rivals), events="".join(events),
                   ab="".join(ab_history))
    record.update(method=method, dose=dose, parents=parents, retired=retired, reference=reference,
                  promotions=events.count("p"),
                  wrong_promotions=sum(e == "p" and c != "AB" for e, c in zip(events, challengers)),
                  first_ab=next((i+1 for i in range(base.SHIFT, len(leaders)) if leaders[i] == "AB"), None))
    return record, trace


def compare(votes, duel):
    deadline = (128 if duel["dose"] else 64) if duel["case"] == "alias" else None
    within = deadline is None or (duel["recovery"] is not None and duel["recovery"] <= deadline)
    matched = votes["at_shift"] == duel["at_shift"] == "EF"
    faster = (duel["recovery"] is not None and votes["recovery"] is not None and
              duel["recovery"] < votes["recovery"]) if matched else None
    cost = duel["errors"]-votes["errors"]
    return dict(extra=cost, tail_gain=votes["tail"]-duel["tail"], deadline=deadline, within=within,
                faster=faster, passed=duel["passed"] and cost <= 53 and within)


def gate(name, rows, comparisons):
    gains = {}
    if name == "shortcut":
        for dose in (0, 18):
            gains[str(dose)] = sum(c["tail_gain"] for r, c in zip(rows[::2], comparisons, strict=True)
                                   if r["dose"] == dose)
    return dict(tail_gains=gains, passed=all(c["passed"] for c in comparisons)
                and all(g > 0 for g in gains.values()))


def experiment():
    runs, evidence, decisions, pairs = [], [], {}, []
    for name, cases, doses in (("original", ("original",), (0, 18)), ("shortcut", ("alias",), (0, 18)),
                               ("confirm", ("original", "alias"), (36,))):
        block, trials = [], []
        for args in product(cases, (0, 1), (False, True), doses):
            for method in ("votes", "duel"):
                row, log = train(*args, method)
                block.append(row)
                evidence.append(log)
            trials.append(compare(*block[-2:]))
        runs.extend(block)
        pairs.extend(trials)
        decisions[name] = gate(name, block, trials)
        if not decisions[name]["passed"]:
            break
    return dict(runs=runs, pairs=pairs, gates=decisions), evidence


def save(out, result, evidence):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use an empty folder")
    out.mkdir(parents=True, exist_ok=True)
    template = Path(__file__).with_name("short_duels.html.in").read_text(encoding="utf-8")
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
