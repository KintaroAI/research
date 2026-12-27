"""Column 28. Rebuild choices from weighted successes, independent of the training code."""

from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import sys

from verify_noisy_feedback import LEGAL
from verify_local_agreement import Consensus, snapshot
from verify_short_duels import pending, rank
from verify_sparse_discovery import (TEMPORAL, STEPS, check, inspect, regenerate, reverse, address)


class Record:
    """Numerator and power of two for the success rate of each active side."""

    def __init__(self):
        self.values = {(c, d): (1, 1) for c in TEMPORAL for d in (0, 1)}
        self.sums = dict.fromkeys(TEMPORAL, Fraction(1))

    def update(self, c, side, hit):
        z, e = self.values[c, side]
        self.values[c, side] = (z*7 + (hit << e), e+3)
        self.sums[c] = sum(Fraction(n, 1 << exponent)
                           for n, exponent in (self.values[c, i] for i in (0, 1)))

    def displayed(self, c):
        return int(5000*(2-self.sums[c])) if c in self.sums else None


def recount(case, seed, hidden, dose, method, raw):
    bad = set(Random(25000+seed).sample(range(1, 1793), 18)) if dose else set()
    check(len(bad) == dose, "Flips")
    banks = {c: [Consensus(), Consensus()] for c in TEMPORAL}
    rates = Record()
    sched, rivals, eligible, shown = [], [], [], []
    samples = {}
    wrong = incomplete = 0
    available, top = rank(banks)
    winner, cursor = max(top), "ZZ"
    lost = {"34": None} if hidden else {"12": None, "34": None}
    leaders, challengers, alternates, events, history = [], [], [], [], []
    probes, receipts, hits, activity, counts, good, ab = [], [], [], [], [], [], []
    collapse = unique = retired = None
    check(len(raw["tests"]) == len(STEPS), "Checkpoint count")
    rows = regenerate(raw["scenes"], seed, hidden, case)
    for t, ((order, bits, true), wires, expected) in enumerate(
            zip(rows, raw["messages"], raw["marks"], strict=True), 1):
        leaders.append(winner)
        if winner == "AB":
            if t > 1280 and "first" not in samples:
                samples["first"] = snapshot(banks, hidden)
            side = reverse(order, "AB")
            direction = banks["AB"][side]
            target_pair = [None if hidden else "12", "34"][side]
            p = direction.leader
            wrong += p != target_pair
            incomplete += target_pair is not None if p is None else direction.status(p)[1] not in LEGAL
        spare = [c for c in available if c != winner]
        tied = set(spare) & top
        rival = max(tied, key=lambda c: (rates.sums[c], c), default="..")
        priority = (method == "priority" and t % 2 == 0 and rival != ".." and
                    8*(rates.sums[rival]-rates.sums[winner]) >= 1)
        if priority:
            opponent = rival
        elif spare:
            cursor = max((c for c in spare if c < cursor), default=max(spare))
            opponent = cursor
        else:
            opponent = ".."
        sched.append("p" if priority else "r" if spare else ".")
        rivals.append(rival)
        eligible.append("1" if "AB" in top else "0")
        shown.append([rates.displayed(c) for c in (winner, opponent, rival, "AB")])
        challengers.append(opponent)
        selected = [winner, opponent] if spare else [winner]
        offers = [banks[c][reverse(order, c)].predict(bits) for c in selected]
        alternates.append(offers[1] if spare else ".")
        y = str(1-int(true)) if t in bad else true
        hits.append(str(int(offers[0] == true)))
        receipts.append(str(int(offers[0] == y)))
        for cue, guess in zip(selected, offers, strict=True):
            rates.update(cue, reverse(order, cue), int(guess == y))
        num = 0
        for cue, wire in zip(selected, wires, strict=True):
            d = reverse(order, cue)
            bank = banks[cue][d]
            patches = [(p, address(p, bits)) for p in bank.choose(4)]
            check(cue+str(d)+"".join(p+str(z) for p, z in patches) == wire,
                  f"Receiver selection or observations at {t}")
            num += len(patches)
            bank.learn(patches, y)
        counts.append(num)
        before = top
        available, top = rank(banks)
        activity.append(format(len(available), "x"))
        marks = {}
        if winner not in top:
            winner = max(top)
            history.clear()
            event = "rank"
        else:
            event = "hold"
            if opponent in (before & top) and offers[0] != offers[1]:
                event = "win" if offers[1] == y else "loss"
            history.append((top, opponent, event))
            # Examine the previous 64 meetings for a still-valid win.
            if event == "win" and opponent in pending(history[:-1][-64:], t-1):
                winner, event = opponent, "promote"
                history.clear()
            marks = pending(history, t)
        events.append(event[0])
        check(marks == expected, f"Outstanding wins at {t}")
        if available == ["AB"] and unique is None:
            unique = t
        if not available and collapse is None:
            collapse = t
        if "EF" not in available and retired is None:
            retired = t
        a, b = banks["AB"]
        ab.append((a.leader or "..")+(b.leader or ".."))
        if t == 1280:
            parents = [a.view(), b.view()]
            samples["shift"] = snapshot(banks, hidden)
        for p in lost:
            d = a if p == "12" else b
            if lost[p] is None and d.status(p)[2]:
                lost[p] = t
        left = a.leader is None if hidden else a.leader == "12" and a.status("12")[1] == "0001"
        good.append(winner == "AB" and left and b.leader == "34" and b.status("34")[1] == "1110")
        if t in STEPS:
            probes.append(inspect(t, winner, available, banks[winner], hidden, raw["tests"][len(probes)]))
    state = {c: [b.export() for b in pair] for c, pair in banks.items()}
    check(state == raw["cells"], "Bank states")
    check({c: [b.totals() for b in pair] for c, pair in banks.items()} == raw["counts"], "Vote totals")
    reasons = Counter(row[2] for pair in state.values() for _, group in pair for row in group)
    check(sum(reasons.values()) == 450 and sum(counts) == sum(row[0] for pair in state.values()
          for _, group in pair for row in group), "Total observations")
    check(len(hits) == 1792 and max(counts) <= 8, "Budget")
    stable = max((i+2 for i, ok in enumerate(good) if not ok), default=1) if good[-1] else None
    costs = dict(returns=1792, comparisons=sum(map(len, raw["messages"])), pairs=sum(counts),
                 peak=max(counts), votes=reasons["votes"], conflicts=0, partial=0)
    recorded = dict(leader="".join(leaders), hits="".join(hits), feedback="".join(receipts),
                    traffic="".join(map(str, counts)), possible="".join(activity))
    row = dict(case=case, seed=seed, hidden=hidden, flips=sorted(bad), costs=costs,
               switches=sum(a != b for a, b in zip(leaders[1:], leaders[:-1])),
               errors=hits.count("0"), tail=hits[-512:].count("0"), stable=stable,
               recovery=max(0, stable-1280) if stable else None, unique=unique, collapse=collapse,
               lost=lost, at_shift=leaders[1280], checkpoints=probes,
               passed=probes[-1]["passed"], history=recorded)
    recorded.update(secondary="".join(challengers), alternate="".join(alternates),
                    events="".join(events), ab="".join(ab))
    row.update(method=method, dose=dose, parents=parents, retired=retired, reference=None,
               promotions=events.count("p"), wrong_promotions=sum(e == "p" and c != "AB"
               for e, c in zip(events, challengers)), first_ab=next((t for t in range(1281, 1793)
               if leaders[t-1] == "AB"), None))
    # A receiver retires at most once. That last update is the only one it skips scoring.
    row["spatial"] = dict(snapshots=samples, predictions=leaders.count("AB"), wrong=wrong,
                          incomplete=incomplete, evaluations=sum(counts)-reasons["votes"])
    if method == "agreement" and seed < 2:
        block = json.dumps([row, raw], sort_keys=True, separators=(",", ":"))
        row["reference"] = sha256(block.encode()).hexdigest()
    priorities = [i for i, mode in enumerate(sched, 1) if mode == "p"]
    for_ab = [i for i in priorities if challengers[i-1] == "AB"]
    first = next((t for t in range(1281, 1793) if leaders[t-1] == "AB" or challengers[t-1] == "AB"), None)
    check(all(i % 2 == 0 for i in priorities) and len(priorities) <= 896, "Rotation minimum")
    row["schedule"] = dict(turns="".join(sched), best="".join(rivals), tied="".join(eligible),
                           rates=shown, first=first, extra=len(priorities), ab=len(for_ab),
                           tail=sum(i > 1280 for i in priorities), tail_ab=sum(i > 1280 for i in for_ab))
    return row


def verify_records(data, traces):
    cases = list(product(("original", "alias"), (0, 1), (False, True), (0, 18)))
    cases.extend(product(("original", "alias"), (2, 3), (False, True), (0, 18)))
    rows = data["runs"]
    check(len(rows) == len(traces) == 2*len(data["pairs"]) and len(rows) in (16, 32, 64), "Run count")
    for i, (row, trace) in enumerate(zip(rows, traces, strict=True)):
        actual = recount(*cases[i//2], ("agreement", "priority")[i%2], trace)
        check(actual == row, f"Mismatch in row {i}: {[k for k in actual if actual[k] != row.get(k)]}")
        print(i, row["method"], row["promotions"], "promotions,", row["errors"], "errors")
    allowed = True
    names = ("original", "shortcut", "blind_original", "blind_shortcut")
    check(list(data["gates"]) == list(names[:len(rows)//16]), "Stage order")
    for k, name in enumerate(names):
        present = len(rows) > 16*k
        check((name in data["gates"]) == present == allowed, f"Stage admission {name}")
        if not present:
            continue
        passed_gate = True
        gain = Counter()
        for pos in range(8*k, 8*k+8):
            a, b = rows[2*pos:2*pos+2]
            d = b["errors"]-a["errors"]
            budget = (64 if b["dose"] == 0 else 128) if b["case"] == "alias" else None
            within = not budget or (b["stable"] is not None and b["stable"] <= 1280+budget)
            faster = None
            if a["at_shift"] == b["at_shift"] == "EF":
                faster = None not in (a["recovery"], b["recovery"]) and a["recovery"] > b["recovery"]
            passed = b["passed"] and d < 54 and within
            if name.endswith("shortcut") and not b["hidden"] and not b["dose"] and faster is False:
                passed = False
            pair = dict(extra=d, tail_gain=a["tail"]-b["tail"], deadline=budget, within=within,
                        faster=faster, passed=passed)
            check(data["pairs"][pos] == pair, "Paired decision")
            if name.endswith("shortcut"):
                gain[str(b["dose"])] += pair["tail_gain"]
            passed_gate &= passed
        passed_gate &= all(x > 0 for x in gain.values())
        check(data["gates"][name] == dict(tail_gains=dict(gain), passed=passed_gate), "Wrong gate verdict")
        if k < 2:
            allowed &= passed_gate
    print("Verified", len(rows)*1792, "scenes,", len(rows)*450, "receivers,",
          sum(r["costs"]["pairs"] for r in rows), "messages,",
          sum(r["spatial"]["evaluations"] for r in rows), "agreement scores,",
          sum((64 << r["hidden"])*720*len(STEPS) for r in rows), "answers and stage decisions.")


def verify(folder):
    files = ("summary.json", "evidence.json", "comparison.html")
    expected = "".join(f"{sha256((folder/k).read_bytes()).hexdigest()}  {k}\n" for k in files)
    check((folder/"SHA256SUMS").read_text() == expected, "Archive checksums")
    report, evidence, viewer = [(folder/k).read_text(encoding="utf-8") for k in files]
    template = Path(__file__).with_name("prioritize_challengers.html.in").read_text(encoding="utf-8")
    check(template.count("__RESULTS__") == 1 and template.replace("__RESULTS__", report.strip()) == viewer,
          "Viewer data")
    verify_records(json.loads(report), json.loads(evidence))


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
