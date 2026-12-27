"""Column 31. Protect the first conflict only with repeated prior observations."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import error_reserve as parent
from error_reserve import base, prior, observe, status, changes
from first_conflict import first_conflicts, differences, CONTROL, STAGES


METHODS = ("votes", "reserve", "supported")


class Supported(parent.Local):
    def teach(self, symbol, y):
        # A negative value after the first rise of m proves fewer than 16
        # prior observations. Check support before counting the current patch.
        eligible = self.minimum() == 0 and all(sum(patch) >= 2 for patch in self.counts)
        super().teach(symbol, y)
        if eligible and self.balance < 0:
            self.balance = 0


def learner(method):
    if method not in METHODS:
        raise ValueError(method)
    net = parent.Learner("reserve" if method == "supported" else method)
    if method == "supported":
        for banks in net.banks.values():
            for bank in banks:
                bank.receivers = {p: Supported(True) for p in base.PAIRS}
    return net


def coverage(ledger, first, flips, method, hidden):
    """First-conflict diagnostics, never read by the learner."""
    audit = {}
    for key, (scene, n, real) in first.items():
        counts = [0]*4
        for _, code, *_ in ledger[key][:n]:
            counts[code//2] += 1
        # For a hidden stream EF012 cannot be a reliable shortcut.
        former = (key == "EF134" or (key == "EF012" and not hidden)) and scene <= base.SHIFT
        kind = "AB" if real else "EF" if former else "other"
        protected = method == "supported" and n < 16 and min(counts) >= 2
        audit[key] = [counts, kind, scene in flips, protected]
    return audit


def train(case, seed, hidden, noisy, method):
    net = learner(method)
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
    if method == "votes" and seed < 2:
        # The old archive's 256-scene criterion is only used for identity checks.
        timed = case == "alias" and row["at_shift"] == "EF"
        limit = recovery is not None and recovery <= 256 if timed else None
        ref = prior.parent_digest(dict(row, on_time=limit, success=row["passed"] and limit is not False), trace)
        if ref != parent.REFERENCES[8*int(case == "alias")+4*seed+2*int(hidden)+int(noisy)]:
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
    if seed < 2 and method != "supported":
        index = (16*int(case == "alias")+8*seed+4*int(hidden)+2*int(noisy)+int(method == "reserve"))
        if prior.parent_digest(row, trace) != CONTROL[index]:
            raise ValueError("Column 29 control changed")
    row["first"] = first_conflicts(ledger, hidden)
    row["coverage"] = coverage(ledger, row["first"], flips, method, hidden)
    return row, trace


def experiment():
    rows, traces, comparisons, gates = [], [], [], {}
    for stage, case, seeds in STAGES:
        primary, trials = [], []
        for seed, hidden, noisy in product(seeds, (False, True), (False, True)):
            for method in METHODS:
                row, trace = train(case, seed, hidden, noisy, method)
                rows.append(row)
                traces.append(trace)
            votes, reserve, supported = rows[-3:]
            primary.extend([votes, supported])
            result = parent.compare(votes, supported)
            trials.append(result)
            comparisons.append(dict(result, change=supported["errors"]-reserve["errors"],
                                    first=differences(reserve, supported, *traces[-2:])))
        gates[stage] = parent.gate(case, primary, trials)
        if not gates[stage]["passed"]:
            break
    return dict(runs=rows, comparisons=comparisons, gates=gates), traces


def save(out, result, evidence):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use an empty folder")
    out.mkdir(parents=True, exist_ok=True)
    template = Path(__file__).with_name("repeated_patches.html.in").read_text(encoding="utf-8")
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
