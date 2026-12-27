"""Column 28. Use pre-learning errors to offer extra trials to a promising rival."""

import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import local_agreement as parent
from local_agreement import duels, prior, base


# Column 27 Agreement [row, trace] in case, seed, hidden, dose order.
REFERENCES = (
    "9bd86da1de50e5f0205558f5589eead6d9f885ac0be17890f2ce2d63e2a7f100",
    "dc97e54c311fd9f897d3321e401c45602d33731f3a105fa23c869a66d4f320bd",
    "d041f296acf3d1cb2d8a68227871288ae6509ff801f647f4c6bbaf55cbea77ce",
    "0a7a1a286d01519b81b056c3f338bd740c5be0d4df88463d5ab495f4b52fa0b8",
    "716cb810f434b7b37a420979768340ad856d62ed126473ef83ab3cf8a78e6fa3",
    "917ba6f7e3afa01e3d7380cae537d7c618df0cc4358b48d1a40d115f32043167",
    "1f8e3a22d2d0f2c403059108dc56688734c49d0793f4769048fcbcb2bc69e61d",
    "a5e653956851740524f3c733abaf09dcd773c587e18244efee52bfd2e3b0852f",
    "5cda8f6a1da76b4a8ce6b3a5c273df625866850d338574e6bc0cba55a768ab58",
    "f035db87f3f70599f94f06ac1e043d7ea290b9314e3f0f6174add4b7170a5454",
    "075891e432f7705f240897f28d944531530bb3d2b698f8727f97fe4af3d06c97",
    "66462b8987408b6725e6b97961af4d131def78442cd5d8073ac984e1b7cd508e",
    "36559f0667124658205e2a05b37caf3c0a7c12ecea75b567dd10862c2b085e08",
    "a1a403466db349eb47900a1cb78e45fc6b19c5cb07114401772903e971b4018a",
    "23d18422e8ff74702f5d275f09cbc2bb53b8471edbdcb416b31f44757559f495",
    "c38f776294f0ccf59bd181df3c371352b90c5636cfdd92e7bdde93fd422e5ae0")


class Learner(duels.Learner):
    """Identical spatial competition and cue duels, with optional priority turns."""

    def __init__(self, method):
        if method not in ("agreement", "priority"):
            raise ValueError(method)
        super().__init__("duel")
        for banks in self.banks.values():
            for bank in banks:
                bank.receivers = {p: parent.Local() for p in base.PAIRS}
        self.priority_turns = method == "priority"
        # Agreement tracks the same estimates for the observer only.
        self.losses = {c: [Fraction(1, 2)]*2 for c in base.CUES}
        self.turn = None
        self.rival = None

    def error(self, cue):
        a, b = self.losses[cue]
        return (a+b)/2

    def recruit(self, leader):
        # The previous update supplied structural rank. No current order, bits
        # or predictions enter this decision. Candidate order resolves ties.
        tied = [c for c in base.CUES if c != leader and c in self.selection.top
                and any(b.live for b in self.banks[c])]
        self.rival = min(tied, key=self.error, default=None)
        if (self.priority_turns and self.selection.t % 2 == 1 and self.rival is not None
                and self.error(leader)-self.error(self.rival) >= Fraction(1, 16)):
            self.turn = "p"
            return [leader, self.rival]
        selected = super().recruit(leader)
        self.turn = "r" if len(selected) == 2 else "."
        return selected

    def feedback(self, correct):
        if self.pending is None or type(correct) is not int or correct not in (0, 1):
            raise ValueError("Expected one bit after both predictions")
        answer, calls = self.pending
        predictions = [answer, self.alternate][:len(calls)]
        label = answer if correct else 1-answer
        event = super().feedback(correct)
        for (cue, d, _), guess in zip(calls, predictions, strict=True):
            self.losses[cue][d] = (7*self.losses[cue][d]+int(guess != label))/8
        return event

    def diagnostic(self):
        """Display errors in basis points rounded down, never used to recruit."""
        _, calls = self.pending
        leader = calls[0][0]
        other = calls[1][0] if len(calls) == 2 else None
        scores = [int(self.error(c)*10000) if c else None for c in (leader, other, self.rival, "AB")]
        return self.turn, self.rival or "..", "AB" in self.selection.top, scores


def schedule(diagnostics, others, leaders):
    turns, best, tied, errors = zip(*diagnostics, strict=True)
    extras = [code == "p" for code in turns]
    offers = [extra and c == "AB" for extra, c in zip(extras, others, strict=True)]
    first = next((t for t in range(base.SHIFT+1, len(leaders)+1)
                  if "AB" in (leaders[t-1], others[t-1])), None)
    return dict(turns="".join(turns), best="".join(best), tied="".join(str(int(i)) for i in tied),
                rates=list(errors), first=first, extra=sum(extras), ab=sum(offers),
                tail=sum(extras[base.SHIFT:]), tail_ab=sum(offers[base.SHIFT:]))


def train(case, seed, hidden, dose, method):
    model = Learner(method)
    diagnostics = []
    bad = duels.flips(seed, dose)
    scenes, messages, checks, tests, traffic = [], [], [], [], []
    leaders, rivals, others, hits, replies, possible, events, marks = [], [], [], [], [], [], [], []
    dropped = {p: None for p in (["34"] if hidden else ["12", "34"])}
    stable = unique = collapse = retired = first = None
    ab_history, quality, snapshots = [], [], {}
    for t, (order, gaps, x) in enumerate(base.scenes(seed, case), 1):
        guess = model.predict(base.puzzle.opening(order, gaps), x[:6])
        diagnostics.append(model.diagnostic())
        calls = model.pending[1]
        leader, side = calls[0][:2]
        leaders.append(leader)
        others.append(calls[1][0] if len(calls) == 2 else "..")
        rivals.append("." if model.alternate is None else str(model.alternate))
        if leader == "AB":
            if t > base.SHIFT and first is None:
                first = t
                snapshots["first"] = parent.inspect_bank(model, hidden)
            quality.append(parent.selected_quality(model, hidden, side))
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
            snapshots["shift"] = parent.inspect_bank(model, hidden)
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
    row["spatial"] = dict(snapshots=snapshots, predictions=len(quality),
                          wrong=sum(x for x, y in quality), incomplete=sum(y for x, y in quality),
                          evaluations=sum(getattr(r, "evaluations", 0) for banks in model.banks.values()
                                          for b in banks for r in b.receivers.values()))
    if method == "agreement" and seed < 2:
        ref = prior.parent_digest(row, trace)
        if ref != REFERENCES[8*int(case == "alias")+4*seed+2*int(hidden)+int(bool(dose))]:
            raise ValueError("Divergence from Column 27")
        row["reference"] = ref
    row["schedule"] = schedule(diagnostics, others, leaders)
    return row, trace


def experiment():
    runs, evidence, decisions, pairs = [], [], {}, []
    for name, case, seeds in (("original", "original", (0, 1)), ("shortcut", "alias", (0, 1)),
                              ("blind_original", "original", (2, 3)), ("blind_shortcut", "alias", (2, 3))):
        block, trials = [], []
        for args in product(seeds, (False, True), (0, 18)):
            for method in ("agreement", "priority"):
                record, log = train(case, *args, method)
                block.append(record)
                evidence.append(log)
            trials.append(parent.compare(*block[-2:]))
        runs.extend(block)
        pairs.extend(trials)
        decisions[name] = duels.gate("shortcut" if case == "alias" else "original", block, trials)
        # Both held-out schedules are one confirmation stage.
        if name in ("original", "shortcut") and not decisions[name]["passed"]:
            break
    return dict(runs=runs, pairs=pairs, gates=decisions), evidence


def save(out, result, evidence):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use an empty folder")
    out.mkdir(parents=True, exist_ok=True)
    template = Path(__file__).with_name("prioritize_challengers.html.in").read_text(encoding="utf-8")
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
