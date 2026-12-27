"""Column 30. Change the initial local balance. Keep every update from Column 29."""

import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import error_reserve as parent
from error_reserve import base, prior, observe, status, changes


METHODS = ("votes", "reserve", "full")
STAGES = (("ordinary", "original", (0, 1)),
          ("perfect", "alias", (0, 1)),
          ("held_ordinary", "original", (2, 3)),
          ("held_perfect", "alias", (2, 3)))

# Column 29 compact sorted JSON [row, trace], in stage, seed, hidden, noisy, method order.
CONTROL = (
    "3edad67603db354f7897c1ee85ba750ed4458f92b7e9c2176ca3b68bed15d72a",
    "2477a9fa0e6e0188e970f5c390c2dc1603e46226d14d01f9ff5ecf070134ee21",
    "80a03be575352ddf1251740121ee87f211ec6e47d8792b0c2c132385452e077b",
    "d94b145aa3e2a093b1fe3892c99242b783cc7b8a6e2a2229b232b5218c3b086c",
    "77ecb61b38a38aa5130f4fbebef8876462fc6bb7f9bb2c1487d2685172b479de",
    "f582065b923f1dc50b39e74001a105c313ee84eddaefb6f90fc97c6f1cdc5ee4",
    "08ca449e530be1aa5527dcda22e8c8e4293a674c4bc194fb2713c5e3bd304bb6",
    "12c7ba5a916d29300d286c049c7ce1f4887f82c5e5882f80e17ca2763dca6abb",
    "b930a40b4d46d3a3bcf5eb6b865629d5883d7171b842521a5ebb0c98ee1b0d2e",
    "62218f2c6c8a8caae13634f9ce853694ef4ca7e293906550de1639871fbeaec3",
    "fc89a8b927beb37d41ec7ae997cd7c82d51c53c4533d7cee33918a5f57513d2e",
    "62180e8d1ca92ac91e1260169f2cea12739a2d091a38ed4536fd305d2a61f462",
    "1b6af40ab6ed352f7448fe6d0ff091fb16bd19d506c1a7df6b6224e5130a64fc",
    "9ee6d9721147d5f174cf794ef6140f396c2f8082b5d218d157250cb7b57aea2b",
    "008372a00ff430a96ac8e1d44490bce49eba8e43f68f69f59595cf0a5640dd57",
    "08b8d3dda4ae2f969de0f73dcc7a3d3c97ad623732b31209e897188bedac26b0",
    "14cc338a4ed17836cafdbe07f47de913655dbd3cea9601e2900cdd63ccbbd763",
    "ed4241cf9a670d3b8e8828e9136bfa60a0b96f40da94207167e8c31c326e0bf3",
    "ff1c7170b073d059ba6af22ee3a62c7024b5bde4c662ced1a1acb764f2d6cca2",
    "c15a935f0d3fef71119d54f2854a0af0e911c175a3e1874a9a716a01f2281998",
    "3d18bd606d96eb29f3d2aece87a183073e4fde9d8cff84cd9b6a12568b515994",
    "35a9adf167b9e14c20589b3aa65256ad95e5cdf0ffa38c560b91d5302c345963",
    "7e5375487139882a1ac3b661aa55c20b93858e139a724e47e6e7e385fdb4f4b3",
    "0c2cdb00704c7b8115e73ab07b5b78f684f89bd96a1ce1dc2c40bf68ddf170f8",
    "cc3b6188db506b9772f3e96616f231146f7efca13e2b2c738707f0c19d88570c",
    "9f0395a891853e09e2a04a87d7743ec1928aad1ae4449652bb37cb8b28c23743",
    "0bbee74c0a850732fcaab1973f8071225bf913dc395abbc57dca58ea08363625",
    "301a938c27225ed0e41877c27d54f930a54e053ecd7cc808652b367ec2e9e509",
    "1c8b0a0e9936548fb20fb78d04fb1525f23ee5e87f23e2454d064f2e61f19684",
    "cf60040ebe0146a53fb52b503b55f833a6d61659aa65a881094b0e49a411ee13",
    "480194ee281677403cf9d35595c4f2fbc97fec6de6e5d429e7fe1aab5336a753",
    "02a6b970d50a8315fbf3484ab4128e706136e6d2b6ea9f47be20b10f1326dcf2",
)


def learner(method):
    net = parent.Learner("reserve" if method == "full" else method)
    if method == "full":
        for banks in net.banks.values():
            for bank in banks:
                for receiver in bank.receivers.values():
                    receiver.balance = 16
    return net


def first_conflicts(ledger, hidden):
    """Diagnostics only. Identify the first rise of m and the number of prior observations."""
    useful = {"AB134"} if hidden else {"AB012", "AB134"}
    first = {}
    for name, events in ledger.items():
        for prev, (t, _, _, m, _) in enumerate(events):
            if m:
                first[name] = [t, prev, int(name in useful)]
                break
    return first


def differences(reserve, full, left, right):
    """First divergent decisions, in scene time. Equal truths imply that hits identify guesses."""
    def first(x, y, width=1):
        return next((j//width+1 for j, (a, b) in enumerate(zip(x, y, strict=True)) if a != b), None)
    return dict(query=first(left["messages"], right["messages"]),
                pair=first(reserve["selected"], full["selected"], 5),
                cue=first(reserve["history"]["leader"], full["history"]["leader"], 2),
                guess=first(reserve["history"]["hits"], full["history"]["hits"]))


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
    if seed < 2 and method != "full":
        index = (16*int(case == "alias")+8*seed+4*int(hidden)+2*int(noisy)+int(method == "reserve"))
        if prior.parent_digest(row, trace) != CONTROL[index]:
            raise ValueError("Column 29 control changed")
    row["first"] = first_conflicts(ledger, hidden)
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
            votes, reserve, full = rows[-3:]
            primary.extend([votes, full])
            result = parent.compare(votes, full)
            trials.append(result)
            comparisons.append(dict(result, change=full["errors"]-reserve["errors"],
                                    first=differences(reserve, full, *traces[-2:])))
        gates[stage] = parent.gate(case, primary, trials)
        if not gates[stage]["passed"]:
            break
    return dict(runs=rows, comparisons=comparisons, gates=gates), traces


def save(out, result, evidence):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use an empty folder")
    out.mkdir(parents=True, exist_ok=True)
    template = Path(__file__).with_name("first_conflict.html.in").read_text(encoding="utf-8")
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
