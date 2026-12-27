"""Column 29. Temporarily lower priority after local conflicts. Retain lifetime Votes."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import noisy_feedback as prior
from noisy_feedback import base


# Column 25 Votes [summary, evidence] in case, seed, hidden, noisy order.
REFERENCES = (
    "d471a394c2adbfe32d86ea1d5f303b6837156759b024daed0040187edbaed84a",
    "111339c5850b4f513ec04144db9b9d854a57f9ef513626fef5fdd05bc6a10a73",
    "49fb1231d00f626ba0b93be02c361fe57966db33eb0c1f81e5abe8292577f388",
    "a7a40de551c312d554dbeca32fa5b7bf35153dd8d7ed6f2273357c0c669a6a86",
    "d356d3e7701449a2b4e4a7442be1bef8a7401bc215295c23168f75f65e7136cd",
    "ccf7c3181ac5c727b190cf58bbf9e851e9ec9517aa73be2c21c3c7bac0c1d9ea",
    "14806b4ba2d97d76a97d2dec91b4396c9afbf3c0655b54204f3d98a9120545b7",
    "a36af9a58d653ea8585d37361a8a9ddd296ec681f8da3ba7a6067ed895b801db",
    "7fbb62246b74faf551ef88a59178d5348da3d6a2adb2c4dcb69e1e08b7b95a36",
    "82c99e25b05f662d72cbc77548552358ab5599258c8951a20c32a2d67406dfe4",
    "13be7b314f6664427525dbc2ab94c514241aa3a7d1ff1edc48721a116b058dcc",
    "bd51198323aa8ccea05d35350bb770c932479eb4259b004cfe86552e65bd7b63",
    "f67801ce3fcb85f9af18925d904f2972729ae64d3d6f582964232ba987a0a9ef",
    "6cb67b7262af45f96d13dbafc2d3dff55a2a9fb7c3d693ad2c02202993c9bb3c",
    "1c621828ea51c9df0d7c1a80de1598df19f3dd22a13244615c4f4064a1748c84",
    "a4299d2307c66811e3a5ac71c1d43eabf9056524fe58f8411f27f6981d8c384f")


class Local(prior.Votes):
    """Only balance can affect the new priority. Recompute m from existing counts."""

    def __init__(self, enabled):
        super().__init__()
        self.enabled = enabled
        self.balance = 0

    def teach(self, symbol, y):
        before = self.minimum()
        super().teach(symbol, y)
        delta = -16 if self.minimum() > before else 1
        self.balance = min(16, max(-16, self.balance + delta))

    def priority(self):
        return (self.enabled and self.balance >= 0, *super().priority())


class Bank(prior.VoteBank):
    def __init__(self, enabled):
        super().__init__()
        self.receivers = {p: Local(enabled) for p in base.PAIRS}
        self.ready = True
        self.ready_complete = False

    def update(self, messages, y):
        super().update(messages, y)
        allowed = [self.receivers[p] for p in self.live if self.receivers[p].balance >= 0]
        self.ready = bool(allowed)
        self.ready_complete = any(tuple(r.table) in prior.FUNCTIONS for r in allowed)


class Learner(base.Learner):
    def __init__(self, method):
        if method not in ("votes", "reserve"):
            raise ValueError(method)
        super().__init__("challenge")
        self.enabled = method == "reserve"
        self.banks = {c: (Bank(self.enabled), Bank(self.enabled)) for c in base.CUES}

    def priority(self, cue):
        old = super().priority(cue)
        if not self.enabled:
            return old
        pair = self.banks[cue]
        return (sum(d.ready for d in pair), sum(d.ready_complete for d in pair), *old)


def status(net, cue):
    """Post-update leading pairs and rank components. Votes ignores both ready counts."""
    banks = net.banks[cue]
    flags = [sum(f(b) for b in banks) for f in (
        lambda b: b.ready, lambda b: b.ready_complete, lambda b: bool(b.live), lambda b: b.complete())]
    return ''.join(d.lead or ".." for d in banks)+''.join(map(str, flags))


def observe(ledger, net, t, calls, answer):
    """For visualization only. Index actual observations by cue, direction and pair."""
    for c, side, messages in calls:
        for p, patch in messages:
            r = net.banks[c][side].receivers[p]
            key = c+str(side)+p
            ledger.setdefault(key, []).append([t, patch*2+answer, r.balance, r.minimum(), int(bool(r.retired))])


def changes(ledger):
    warnings, restored, absorbed, conflicts = [], [], [], []
    for name, events in ledger.items():
        balance = m = 0
        for t, _, value, cost, retired in events:
            if cost > m:
                conflicts.append(t)
                if not retired and value >= 0:
                    absorbed.append(t)
            if not retired and balance >= 0 > value:
                warnings.append((t, name))
            if not retired and balance < 0 <= value:
                restored.append((t, name))
            balance, m = value, cost
    return dict(warnings=len(warnings), restored=len(restored), absorbed=len(absorbed),
                conflicts=len(conflicts)), set(warnings)


def train(case, seed, hidden, noisy, method):
    net = Learner(method)
    flips = prior.corruptions(seed) if noisy else set()
    scenes, messages, tests, checks, selected, ledger = [], [], [], [], [], {}
    leaders, replies, hits, possible, traffic = [], [], [], [], []
    lost = {p: None for p in (["34"] if hidden else ["12", "34"])}
    unique = collapse = None
    last_miss = 0
    ab, ef = [], []
    for t, (order, gaps, x) in enumerate(base.scenes(seed, case), 1):
        guess = net.predict(base.puzzle.opening(order, gaps), x[:6])
        _, calls = net.pending
        c, side, active = calls[0]
        selected.append(c+str(side)+(active[0][0] if active else ".."))
        true = base.puzzle.target(order, x, hidden)
        hit = int(guess == true)
        feedback = hit ^ int(t in flips)
        net.feedback(feedback)

        # The audit and ledger cannot alter the learner.
        observe(ledger, net, t, calls, guess if feedback else 1-guess)
        ab.append(status(net, "AB"))
        ef.append(status(net, "EF"))
        scenes.append(order+"".join(map(str, (*gaps, *x, true))))
        messages.append([cue+str(d)+"".join(p+str(z) for p, z in sent)
                         for cue, d, sent in calls])
        leaders.append(c)
        hits.append(hit)
        replies.append(feedback)
        traffic.append(sum(len(sent) for _, _, sent in calls))
        alive = net.alternatives()
        possible.append(len(alive))
        if alive == ["AB"] and unique is None:
            unique = t
        if not alive and collapse is None:
            collapse = t
        if not prior.correct_structure(net, hidden):
            last_miss = t
        for p in lost:
            if lost[p] is None and net.banks["AB"][int(p == "34")].receivers[p].retired:
                lost[p] = t
        if t in base.CHECKS:
            state, test = base.audit(net, t, hidden)
            checks.append(state)
            tests.append(test)

    stable = last_miss+1 if last_miss < len(hits) else None
    recovery = max(0, stable-base.SHIFT) if stable else None
    reasons = [r.retired for banks in net.banks.values() for b in banks for r in b.receivers.values()]
    costs = dict(returns=len(replies), comparisons=sum(map(len, messages)), pairs=sum(traffic),
                 peak=max(traffic), conflicts=0, partial=0, votes=reasons.count("votes"))
    if costs["returns"] != 1792 or max(map(len, messages)) > 2 or costs["peak"] > 8:
        raise ValueError("Communication limit")
    history = dict(leader="".join(leaders), feedback="".join(map(str, replies)),
                   traffic="".join(map(str, traffic)), possible="".join(format(x, "x") for x in possible),
                   hits="".join(map(str, hits)))
    row = dict(seed=seed, case=case, hidden=hidden, policy="challenge", costs=costs,
               switches=sum(x != y for x, y in zip(leaders, leaders[1:])),
               errors=hits.count(0), tail=hits[base.SHIFT:].count(0), stable=stable, recovery=recovery,
               unique=unique, at_shift=leaders[base.SHIFT], checkpoints=checks,
               passed=checks[-1]["passed"], history=history, method=method, noisy=noisy,
               flips=sorted(flips), lost=lost, collapse=collapse, reference=None)
    trace = dict(scenes=scenes, messages=messages, tests=tests, cells=net.cells(),
                 counts={c: [[r.counts for r in d.receivers.values()] for d in pair]
                         for c, pair in net.banks.items()})
    if method == "votes":
        # The old archive's 256-scene criterion is only used for identity checks.
        timed = case == "alias" and row["at_shift"] == "EF"
        limit = recovery is not None and recovery <= 256 if timed else None
        ref = prior.parent_digest(dict(row, on_time=limit, success=row["passed"] and limit is not False), trace)
        if ref != REFERENCES[8*int(case == "alias")+4*seed+2*int(hidden)+int(noisy)]:
            raise ValueError("Divergence from Column 25")
        row["reference"] = ref
    counters, warnings = changes(ledger)
    after = range(base.SHIFT, len(leaders))
    row.update(**counters, selected="".join(selected), ab="".join(ab), ef="".join(ef),
               pre_switches=sum(leaders[i] != leaders[i-1] for i in range(base.SHIFT-63, base.SHIFT)),
               first_warning=next((i+1 for i in after if (i+1, selected[i]) in warnings), None),
               first_ab=next((i+1 for i in after if leaders[i] == "AB"), None),
               first_change=next((i+1 for i in after if leaders[i] != leaders[base.SHIFT]), None))
    trace["ledger"] = ledger
    return row, trace


def compare(votes, reserve):
    extra = reserve["errors"]-votes["errors"]
    shortcut = reserve["case"] == "alias"
    visible = not reserve["hidden"]
    matched = shortcut and votes["at_shift"] == reserve["at_shift"] == "EF"
    faster = (None not in (votes["recovery"], reserve["recovery"])
              and reserve["recovery"] < votes["recovery"]) if matched else None
    failures = []
    if not reserve["passed"] or any(reserve["lost"].values()):
        failures.append("structure")
    if extra > 53:
        failures.append("total")
    if not shortcut and visible and reserve["tail"]:
        failures.append("tail")
    if shortcut and (reserve["recovery"] is None or reserve["recovery"] > 32):
        failures.append("deadline")
    if shortcut and visible and reserve["pre_switches"]:
        failures.append("early")
    return dict(extra=extra, gain=votes["tail"]-reserve["tail"],
                faster=faster, failures=failures, passed=not failures)


def gate(case, rows, pairs):
    by_dose = {}
    passed = all(x["passed"] for x in pairs)
    if case == "alias":
        for noisy in (False, True):
            sample = [(r, p) for r, p in zip(rows[1::2], pairs, strict=True) if r["noisy"] == noisy]
            matched = sum(p["faster"] is True and not r["hidden"] for r, p in sample)
            gains = sum(p["gain"] for r, p in sample)
            by_dose[str(18*int(noisy))] = dict(gain=gains, escapes=matched)
            passed &= matched >= 1 and gains > 0
    return dict(passed=passed, doses=by_dose)


def experiment():
    rows, traces, pairs, gates = [], [], [], {}
    for case in ("original", "alias"):
        batch, trials = [], []
        for seed, hidden, noisy in product((0, 1), repeat=3):
            for method in ("votes", "reserve"):
                row, trace = train(case, seed, bool(hidden), bool(noisy), method)
                batch.append(row)
                traces.append(trace)
            trials.append(compare(*batch[-2:]))
        rows.extend(batch)
        pairs.extend(trials)
        gates[case] = gate(case, batch, trials)
        if not gates[case]["passed"]:
            break
    return dict(runs=rows, pairs=pairs, gates=gates), traces


def save(out, result, evidence):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use an empty folder")
    out.mkdir(parents=True, exist_ok=True)
    template = Path(__file__).with_name("error_reserve.html.in").read_text(encoding="utf-8")
    text = json.dumps(result, separators=(",", ":"))
    ledgers = json.dumps([x["ledger"] for x in evidence], separators=(",", ":"))
    data = {"summary.json": text+"\n", "evidence.json": json.dumps(evidence, separators=(",", ":"))+"\n",
            "comparison.html": template.replace("__RESULTS__", text).replace("__LEDGERS__", ledgers)}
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
    for r in results["runs"]:
        print(r["case"], r["seed"], r["hidden"], r["noisy"], r["method"], r["errors"], r["tail"],
              r["at_shift"], r["recovery"], r["first_warning"], r["warnings"], r["restored"], r["passed"])
    print(results["gates"])
