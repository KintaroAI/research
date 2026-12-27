"""Audit ts-00033 with unpacked rows and explicit omission of the candidate channels."""

import json
from pathlib import Path
import sys

from check_hidden_neighbors import rows
from check_refuse_links import check_fit
from discount_activity import CELLS, N, SEEDS, SOURCES, TASKS, TEST, V, WIDTH, fresh
from refuse_links import training


def check_receiver(fit, validation, tests, parent, task, visible, i, saved):
    x, y, channels = fit
    vx, vy = validation
    targets = [target[i] for target in y]
    err, pair, lookup = check_fit(channels, targets, saved["offered"])
    fallback = int(sum(targets) > N//2)
    a, b = pair
    rest = [j for j in range(WIDTH) if j != a and j != b]
    if len(rest) != 62:
        raise ValueError("Wrong number of background senders")
    # Direct enumeration of the 62 other inputs. No shared total or subtraction.
    balance = [0, 0]
    for row, value in zip(x, targets, strict=True):
        group = int(sum(row[j] for j in rest) >= 32)
        balance[group] += 1 if value else -1
    activity_table = [int(v > 0) if v else fallback for v in balance]
    right = [0,0,0]
    activity, guesses, answers, trace = [], [], [], []
    for row, out in zip(vx, vy, strict=True):
        count = sum(row[j] for j in rest)
        value = lookup[2*row[a]+row[b]]
        target = out[i]
        right[0] += value == target
        right[1] += fallback == target
        right[2] += activity_table[int(count >= 32)] == target
        activity.append(count)
        guesses.append(str(value))
        answers.append(str(target))
        trace.append("." if value == fallback else "+" if value == target else "-")
    local = right[0] - right[1]
    extra = right[0] - right[2]
    first = local >= 4
    second = min(local, extra) >= 4
    hits = [0,0,0,0]
    u, v = parent
    for row, invisible in zip(*tests, strict=True):
        signal = row if visible else invisible
        value = (signal[u] != signal[v]) if task == "xor" else (signal[u] and signal[v])
        proposed = lookup[2*row[a]+row[b]]
        hits[0] += proposed == value
        hits[1] += fallback == value
        hits[2] += (proposed if first else fallback) == value
        hits[3] += (proposed if second else fallback) == value
    exact = pair == [u,v] if visible else None
    expected = dict(pair=pair, table=sum(z << j for j,z in enumerate(lookup)), mistakes=err,
                    offered=saved["offered"], constant=fallback, trace="".join(trace),
                    gain=local, previous=first, keep=second, table_bg=activity_table, activity=activity,
                    gain_bg=extra, pair_bits="".join(guesses), target_bits="".join(answers),
                    exact=exact, hits=hits[0], baseline=hits[1])
    if expected != saved:
        errors = [k for k, value in expected.items() if saved.get(k) != value]
        raise ValueError(f"Mismatch for receiver {i+1} in {task}: {errors}")
    return hits, first, second, exact


def check_counts(checked, visible, phase, expected):
    kept = [c for c in checked if c[phase]]
    forced = sum(c[0][0] for c in checked)
    deployed = sum(c[0][phase+1] for c in checked)
    observed = dict(accepted=len(kept), accepted_hits=sum(c[0][0] for c in kept),
                    forced=forced, deployed=deployed, constant=sum(c[0][1] for c in checked),
                    delta=deployed-forced, forced_exact=sum(c[3] for c in checked) if visible else None,
                    kept_exact=sum(c[3] for c in kept) if visible else None)
    if observed != expected:
        raise ValueError("Bad coverage or prediction totals")


def check(directory):
    data = json.loads((directory / "evidence.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    if (summary["train"], summary["validation"], summary["margin"], summary["test"]) != (512,128,4,1024):
        raise ValueError("Incorrect setup")
    cells, passed = 0, True
    for seed in SEEDS:
        fit, checks, parents = training(seed)
        saved, run = data[str(seed)], summary["runs"][str(seed)]
        if saved["parents"] != list(map(list, parents)):
            raise ValueError("Bad wiring")
        tests = [rows(group,TEST) for group in fresh(seed)]
        for task in TASKS:
            inputs, results = fit[task]
            x = rows(inputs,N)
            channels = list(zip(*x))
            valid_x, valid_y = checks[task]
            vx = rows(valid_x,V)
            for source in SOURCES:
                bank = saved["models"][task][source]
                if len(bank) != CELLS:
                    raise ValueError("Bad receiver count")
                visible = source == "visible"
                training_rows = x, rows(results[source],N), channels
                validation_rows = vx, rows(valid_y[source],V)
                checked = [check_receiver(training_rows, validation_rows, tests, parents[i], task, visible, i, d)
                           for i,d in enumerate(bank)]
                cells += len(checked)
                for index, label in enumerate(("before", "after"), 1):
                    check_counts(checked, visible, index, run[label][task][source])
            pos, neg = (run["after"][task][s] for s in SOURCES)
            total = CELLS*TEST
            flags = dict(exact=pos["kept_exact"] >= 28, cost=(pos["forced"] - pos["deployed"])/total <= .04,
                         accuracy=pos["deployed"]/total >= (.90 if task == "xor" else .95),
                         refusals=CELLS - neg["accepted"] >= 28,
                         fallback=abs(neg["deployed"] - neg["constant"])/total <= .02)
            if task == "common":
                original = run["before"][task]["hidden"]
                flags["extra_refusals"] = original["accepted"] - neg["accepted"] >= 24
                flags["gain"] = (neg["deployed"] - original["deployed"])/total >= .08
            if flags != run["checks"][task]:
                raise ValueError("Incorrect criterion")
            passed &= all(flags.values())
    if passed != summary["passed"]:
        raise ValueError("Incorrect verdict")
    print(f"Checked {cells*28:,} tables, {cells*(N+V):,} activity counts, "
          f"{cells*V:,} votes per gate and {cells*TEST:,} predictions per gate.")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
