"""Check ts-00032 using scalar decisions, individual validation votes and test rows."""

import json
from pathlib import Path
import sys

from check_hidden_neighbors import rows
from check_slow_decoys import contest, scalar_scores
from refuse_links import (CELLS, N, SEEDS, SOURCES, TASKS, TEST, VALIDATE, WIDTH, fresh, training)


def check_fit(x, y, pool):
    # Independent scoring through the excess count over expected agreement.
    strengths = [scalar_scores(channel, y)["centered"] for channel in x]
    ranking = [strengths[j] for j in pool]
    if len(pool) != 8 or len(set(pool)) != 8:
        raise ValueError("Shortlist size")
    best_outside = max(strengths[j] for j in range(WIDTH) if j not in pool)
    if any(a + 1e-12 < b for a, b in zip(ranking, ranking[1:] + [best_outside])):
        raise ValueError("Centering or ranking error")
    return contest(x, y, pool)


def check(directory):
    data = json.loads((directory / "evidence.json").read_text())
    report = json.loads((directory / "summary.json").read_text())
    if (report["train"], report["validation"], report["margin"], report["test"]) != (512, 128, 4, 1024):
        raise ValueError("Bad design")
    n = 0
    passed = {k: True for k in TASKS}
    for seed in SEEDS:
        fit, checks, parents = training(seed)
        saved = data[str(seed)]
        run = report["runs"][str(seed)]
        if saved["parents"] != list(map(list, parents)):
            raise ValueError("Parent history")
        x_test, h_test = [rows(x, TEST) for x in fresh(seed)]
        for task in TASKS:
            x, y = fit[task]
            raw = list(zip(*rows(x, N)))
            valid_x, valid_y = checks[task]
            vx = rows(valid_x, VALIDATE)
            counts = run["counts"][task]
            for source in SOURCES:
                visible = source == "visible"
                vy = rows(valid_y[source], VALIDATE)
                train_y = list(zip(*rows(y[source], N)))
                selected = saved["models"][task][source]
                if len(selected) != CELLS:
                    raise ValueError("Receiver count")
                forced = deployed = constant = accepted = exact = good = conditional = 0
                for i, row in enumerate(selected):
                    err, pair, table = check_fit(raw, train_y[i], row["offered"])
                    majority = int(sum(train_y[i]) > 256)
                    u, v = parents[i]
                    a, b = pair
                    decisions = []
                    for xt, yt in zip(vx, vy, strict=True):
                        guess = table[2*xt[a]+xt[b]]
                        decisions.append("." if guess == majority else "+" if guess == yt[i] else "-")
                    gain = decisions.count("+") - decisions.count("-")
                    keep = gain >= 4
                    actual = pair == [u, v] if visible else None
                    scores = [0, 0]
                    for xt, ht in zip(x_test, h_test, strict=True):
                        target = xt if visible else ht
                        correct = (target[u] != target[v]) if task == "xor" else (target[u] and target[v])
                        scores[0] += table[2*xt[a]+xt[b]] == correct
                        scores[1] += majority == correct
                        deployed += (table[2*xt[a]+xt[b]] if keep else majority) == correct
                    expected = dict(pair=pair, offered=row["offered"], table=sum(v<<i for i,v in enumerate(table)),
                                    mistakes=err, constant=majority, trace="".join(decisions),
                                    gain=gain, keep=keep, exact=actual, hits=scores[0], baseline=scores[1])
                    if row != expected:
                        raise ValueError(f"Receiver mismatch {seed}, {task}, {source}, {i}")
                    forced += scores[0]
                    constant += scores[1]
                    exact += bool(actual)
                    good += bool(actual) and keep
                    accepted += keep
                    conditional += scores[0] * keep
                    n += 1
                expect = dict(accepted=accepted, accepted_hits=conditional, forced=forced, deployed=deployed,
                              constant=constant, delta=deployed-forced, forced_exact=exact if visible else None,
                              kept_exact=good if visible else None)
                if counts[source] != expect:
                    raise ValueError("Incorrect aggregate")
            pos, neg = counts["visible"], counts["hidden"]
            total = CELLS * TEST
            flags = dict(exact=pos["kept_exact"] >= 28, cost=(pos["forced"]-pos["deployed"])/total <= .04,
                         accuracy=pos["deployed"]/total >= (.90 if task == "xor" else .95),
                         refusals=CELLS-neg["accepted"] >= 28,
                         fallback=abs(neg["deployed"]-neg["constant"])/total <= .02)
            if run["checks"][task] != flags:
                raise ValueError("Incorrect decision")
            passed[task] &= all(flags.values())
    expected = passed["and"] and passed["xor"], passed["common"], all(passed.values())
    if (report["original"], report["challenge"], report["robust"]) != expected:
        raise ValueError("Incorrect verdict")
    print(f"Checked {n*28:,} tables, {n*VALIDATE:,} validation votes and {n*TEST:,} deployed predictions.")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
