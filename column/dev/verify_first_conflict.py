"""Independent Column 30 recount. Keep the old initialization and floor the first drop at zero."""

from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import sys

from verify_noisy_feedback import CounterBank, LEGAL
from verify_sparse_discovery import (SPATIAL, TEMPORAL, STEPS, check, inspect, regenerate, reverse, address)


from verify_error_reserve import Review, rank, state, read as read_control


class Floor(Review):
    """Use ordinary Reserve and forgive only the first deficit above 16."""

    def __init__(self):
        super().__init__(True)

    def replay(self, patches, label, stamp, name, ledger, metrics, flags):
        prev = {p: min(self.errors[p].values()) for p, _ in patches}
        CounterBank.learn(self, patches, label)
        for p, z in patches:
            cost = min(self.errors[p].values())
            inc = cost-prev[p]
            check(inc in (0, 1), "Rule minimum increased by more than one")
            before = self.debt[p]
            after = min(32, max(0, before-1+17*inc))
            if inc and not prev[p]:
                after = min(after, 16)
            self.debt[p] = after
            closed = not self.options[p]
            # Until the first drop all balances are nonnegative. Full displays +16.
            value = 16-after if cost else 16
            ledger.setdefault(name+p, []).append([stamp, 2*z+int(label), value, cost, int(closed)])
            metrics["conflicts"] += inc
            if not closed:
                if before <= 16 < after:
                    metrics["warnings"] += 1
                    flags.add((stamp, name+p))
                metrics["absorbed"] += int(inc and after <= 16)
                metrics["restored"] += int(before > 16 >= after)
        active = [p for p in SPATIAL if self.options[p]]
        healthy = [p for p in active if self.debt[p] <= 16]
        self.ready = bool(healthy)
        self.certified = any(self.status(p)[1] in LEGAL for p in healthy)
        self.leader = max(healthy or active, key=lambda p: (len(self.rows[p]), self.n[p], p), default=None)


def read_full(case, seed, hidden, noisy, method, raw):
    bad = set(Random(seed+25000).sample(range(1, 1793), 18)) if noisy else set()
    stats = dict(warnings=0, restored=0, absorbed=0, conflicts=0)
    cells = {c: [Floor() for _ in range(2)] for c in TEMPORAL}
    live = TEMPORAL[::-1]
    last = "ZZ"
    leaders, lengths, active, guesses, rewards = [], [], [], [], []
    probes, selected, good, ab, ef = [], [], [], [], []
    ledger, flags = {}, set()
    lost = {"34":None} if hidden else {"12":None, "34":None}
    unique = collapse = None
    check(len(raw["tests"]) == len(STEPS), "Checkpoint count")
    leader = max(TEMPORAL)
    stream = regenerate(raw["scenes"], seed, hidden, case)
    for t, ((order, x, y), messages) in enumerate(zip(stream, raw["messages"], strict=True), 1):
        leaders.append(leader)
        d = reverse(order, leader)
        bank = cells[leader][d]
        guess = bank.predict(x)
        selected.append(leader+str(d)+(bank.leader or ".."))
        label = str(1-int(y)) if t in bad else y
        guesses.append(str(int(guess == y)))
        rewards.append(str(int(guess == label)))
        calls = [leader]
        candidates = [c for c in live if c != leader]
        if candidates:
            last = max((c for c in candidates if c < last), default=max(candidates))
            calls.append(last)
        used = 0
        for cue, wire in zip(calls, messages, strict=True):
            side = reverse(order, cue)
            path = cue+str(side)
            target = cells[cue][side]
            chosen = [(p, address(p, x)) for p in target.choose(4)]
            check(wire == path+"".join(p+str(z) for p,z in chosen),
                  f"Wrong cue, bank, pairs or patches at {t}")
            target.replay(chosen, label, t, path, ledger, stats, flags)
            used += len(chosen)
        lengths.append(used)
        ranks = {c:rank(ds) for c,ds in cells.items()}
        live = sorted((c for c in ranks if ranks[c][2]), reverse=True)
        leader = max(TEMPORAL, key=lambda c:(ranks[c],c))
        active.append(format(len(live), "x"))
        if live == ["AB"] and unique is None:
            unique = t
        if not live and collapse is None:
            collapse = t
        ab.append(state(cells["AB"]))
        ef.append(state(cells["EF"]))
        a,b = cells["AB"]
        for p in lost:
            if lost[p] is None and not (a if p == "12" else b).options[p]:
                lost[p] = t
        left = a.leader is None if hidden else a.leader == "12" and a.status("12")[1] == "0001"
        right = b.leader == "34" and b.status("34")[1] == "1110"
        good.append(left and right and leader == "AB")
        if t in STEPS:
            probes.append(inspect(t, leader, live, cells[leader], hidden, raw["tests"][len(probes)]))
    check(ledger == raw["ledger"], "Local deficits or credited observations")
    exported = {c:[d.export() for d in pair] for c,pair in cells.items()}
    check(exported == raw["cells"], "Final tables")
    check({c:[d.totals() for d in pair] for c,pair in cells.items()} == raw["counts"], "Counts")
    reasons = Counter(reason for pair in exported.values() for _, rec in pair for _,_,reason in rec)
    check(sum(reasons.values()) == 450 and sum(lengths) == sum(len(z) for z in ledger.values()),
          "Coverage of active messages")
    check(max(lengths) <= 8 and len(guesses) == 1792, "Budget")
    costs = dict(returns=1792, comparisons=sum(map(len,raw["messages"])), pairs=sum(lengths),
                 peak=max(lengths), conflicts=0, partial=0, votes=reasons["votes"])
    history = dict(leader="".join(leaders), feedback="".join(rewards), hits="".join(guesses),
                   traffic="".join(map(str,lengths)), possible="".join(active))
    stable = max((j+2 for j,x in enumerate(good) if not x), default=1) if good[-1] else None
    delay = max(0,stable-1280) if stable is not None else None
    row = dict(case=case, seed=seed, hidden=hidden, policy="challenge", costs=costs,
               flips=sorted(bad), noisy=noisy, lost=lost, collapse=collapse, reference=None,
               errors=guesses.count("0"), tail=guesses[1280:].count("0"), stable=stable, recovery=delay,
               switches=sum(a != b for a,b in zip(leaders[1:],leaders[:-1])),
               unique=unique, at_shift=leaders[1280], checkpoints=probes, passed=probes[-1]["passed"],
               history=history, method=method)
    pre = leaders[1216:1280]
    row.update(**stats, selected="".join(selected), ab="".join(ab), ef="".join(ef),
               pre_switches=sum(i!=j for i,j in zip(pre,pre[1:])),
               first_warning=min((t for t,key in flags if t>1280 and key==selected[t-1]),default=None),
               first_change=next((i for i,c in enumerate(leaders[1280:],1281) if c!=leaders[1280]),None),
               first_ab=next((i for i,c in enumerate(leaders[1280:],1281) if c=="AB"),None))
    return row


def first(x, y):
    return next((i for i, (a,b) in enumerate(zip(x,y,strict=True),1) if a!=b),None)


def chunks(text, n):
    return [text[i:i+n] for i in range(0,len(text),n)]


def review_trial(runs, traces, shortcut, doses):
    a,r,b = runs
    check(traces[0]["scenes"] == traces[1]["scenes"] == traces[2]["scenes"], "Mismatched stream")
    change = b["errors"]-r["errors"]
    detail = dict(query=first(traces[1]["messages"],traces[2]["messages"]),
                  pair=first(chunks(r["selected"],5),chunks(b["selected"],5)),
                  cue=first(chunks(r["history"]["leader"],2),chunks(b["history"]["leader"],2)),
                  guess=first(list(r["history"]["hits"]),list(b["history"]["hits"])))
    gain = a["tail"]-b["tail"]
    extra = b["errors"]-a["errors"]
    failures = []
    faster = None
    if not (b["passed"] and all(t is None for t in b["lost"].values())):
        failures.append("structure")
    if extra >= 54:
        failures.append("total")
    if shortcut:
        if b["stable"] is None or b["stable"]>1312:
            failures.append("deadline")
        if not b["hidden"] and b["pre_switches"]>0:
            failures.append("early")
        if a["at_shift"]==b["at_shift"]=="EF":
            faster = a["recovery"] is not None and b["recovery"] is not None and b["recovery"] < a["recovery"]
        dose = doses["18" if b["noisy"] else "0"]
        dose["gain"] += gain
        dose["escapes"] += int(faster is True and not b["hidden"])
    elif not b["hidden"] and b["tail"]:
        failures.append("tail")
    return dict(extra=extra,gain=gain,faster=faster,failures=failures,passed=not failures,
                first=detail,change=change)


def recount(result, traces):
    runs = result["runs"]
    check(len(runs) in (24,48,72,96) and len(runs)==len(traces)==3*len(result["comparisons"]), "Case counts")
    decisions = {}
    for stage, name in enumerate(("ordinary","perfect","held_ordinary","held_perfect")):
        check(len(runs) >= 24*(stage+1), "Missing admitted stage")
        shortcut = stage % 2
        doses = {"0":dict(gain=0,escapes=0), "18":dict(gain=0,escapes=0)} if shortcut else {}
        success = True
        seeds = range(2*(stage//2),2*(stage//2)+2)
        cases = product(seeds,(False,True),(False,True),("votes","reserve","full"))
        for i,(seed,hidden,noisy,method) in enumerate(cases,stage*24):
            row, raw = runs[i], traces[i]
            read = read_full if method == "full" else read_control
            actual = read(("original","alias")[shortcut],seed,hidden,noisy,method,raw)
            if seed >= 2:
                actual["reference"] = None
            firsts = {}
            for key, history in raw["ledger"].items():
                for j,(t,_,value,cost,_) in enumerate(history):
                    if cost==1:
                        useful = key=="AB134" or (not hidden and key=="AB012")
                        firsts[key] = [t,j,int(useful)]
                        check(value == (0 if method=="full" else min(j-16,0)), "First-drop balance")
                        break
            actual["first"] = firsts
            check(row==actual, f"Case {i} differs in {[k for k in actual if row.get(k)!=actual[k]]}")
            if method == "full":
                decision = review_trial(runs[i-2:i+1],traces[i-2:i+1],shortcut,doses)
                check(decision==result["comparisons"][i//3], "Wrong case verdict")
                print(name, seed, hidden, noisy, len(firsts), "first conflicts,", row["errors"], "errors")
                success &= decision["passed"]
        success &= all(d["gain"]>0 and d["escapes"]>0 for d in doses.values())
        decisions[name] = dict(passed=success,doses=doses)
        if not success:
            break
    check(decisions==result["gates"] and len(decisions)*24==len(runs), "Gate admission")
    print("Verified", len(runs)*1792, "scenes,", len(runs)*450, "receivers,",
          sum(r["costs"]["pairs"] for r in runs), "messages,",
          sum(len(r["first"]) for r in runs), "first conflict events,",
          sum((64 << r["hidden"])*720*len(STEPS) for r in runs), "test answers and decisions.")


def verify(folder):
    names = ("summary.json","evidence.json","comparison.html")
    raw = [(folder/n).read_bytes() for n in names]
    sums = "".join(f"{sha256(b).hexdigest()}  {name}\n" for b,name in zip(raw,names,strict=True))
    check((folder/"SHA256SUMS").read_text()==sums, "Checksum mismatch")
    summary, traces = map(json.loads, raw[:2])
    template = Path(__file__).with_name("first_conflict.html.in").read_text(encoding="utf-8")
    check(template.count("__RESULTS__")==template.count("__LEDGERS__")==1, "Template markers")
    text = template.replace("__RESULTS__",raw[0].decode().strip())
    expected = text.replace("__LEDGERS__",json.dumps([r["ledger"] for r in traces],separators=(",",":")))
    check(expected.encode()==raw[2], "Viewer data")
    recount(summary,traces)


if __name__=="__main__":
    verify(Path(sys.argv[1]))
