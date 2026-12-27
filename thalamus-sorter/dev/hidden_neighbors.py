"""ts-00029. Recover anonymous local inputs from paired binary histories on CPU.

The learner sees source histories, receiver histories, their length and optional
random candidate pools. Physical addresses are confined to generation and scoring.
"""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import random

SEED = 20261227
WIDTH = 64
TEST = 1024
TRAIN = (16, 64, 256)
METHODS = ("single", "random", "pooled", "split", "full")
TASKS = ("and", "fair", "varying", "noise")


def pack(rows, width):
    """Transpose a list of rows. Bit zero of each channel is the first sample."""
    return tuple(sum(((row >> j) & 1) << t for t, row in enumerate(rows))
                 for j in range(width))


def subset(x, n):
    """Take the same number of observations from the start of each half."""
    k = n // 2
    mask = (1 << k) - 1
    return (x & mask) | (((x >> (max(TRAIN) // 2)) & mask) << k)


def generate(seed=SEED):
    rng = random.Random(seed)
    order = rng.sample(range(WIDTH), WIDTH)
    wiring = [tuple(sorted(pair)) for pair in zip(order, order[1:] + order[:1])]
    rng.shuffle(wiring)
    pools = [tuple(sorted(rng.sample(range(WIDTH), 8))) for _ in range(WIDTH)]

    def bits():
        return rng.getrandbits(WIDTH)

    fair = [bits() for _ in range(max(TRAIN))]
    biased = [bits() & bits() for _ in range(max(TRAIN) // 2)]
    biased += [bits() | bits() for _ in range(max(TRAIN) // 2)]
    new = [bits() for _ in range(TEST)]
    if len(set(fair + biased + new)) != len(fair + biased + new):
        raise RuntimeError("Input row re-use across training and evaluation")

    def outcomes(x, task, n):
        if task == "noise":
            return tuple(rng.getrandbits(n) for _ in wiring)
        if task == "and":
            return tuple(x[a] & x[b] for a, b in wiring)
        return tuple(x[a] ^ x[b] for a, b in wiring)

    held = pack(new, WIDTH)
    worlds = {}
    for task in TASKS:
        x = pack(biased if task == "varying" else fair, WIDTH)
        worlds[task] = dict(train=(x, outcomes(x, task, max(TRAIN))),
                            test=(held, outcomes(held, task, TEST)),
                            parents=None if task == "noise" else wiring)
    return worlds, pools


def pearson(x, y, n):
    """Pearson correlation for binary vectors packed into integers."""
    a, b = x.bit_count(), y.bit_count()
    denominator = a * (n - a) * b * (n - b)
    return (n * (x & y).bit_count() - a * b) / math.sqrt(denominator) if denominator else 0.


def shortlist(x, y, n, method, pool):
    if method == "random":
        return pool
    if method == "full":
        return tuple(range(len(x)))
    if method == "split":
        k = n // 2
        mask = (1 << k) - 1
        strength = [(abs(pearson(a & mask, y & mask, k))
                     + abs(pearson(a >> k, y >> k, k))) / 2 for a in x]
    elif method in ("single", "pooled"):
        strength = [abs(pearson(a, y, n)) for a in x]
    else:
        raise ValueError(method)
    keep = 2 if method == "single" else 8
    ranked = sorted(range(len(x)), key=lambda i: (-strength[i], i))
    return tuple(sorted(ranked[:keep]))


def events(a, b, n):
    """Histories where (a,b) was 00, 01, 10, 11, respectively."""
    mask = (1 << n) - 1
    return mask ^ (a | b), ~a & b, a & ~b, a & b


def choose(x, y, n, candidates):
    best = None
    for a, b in itertools.combinations(candidates, 2):
        errors = 0
        table = 0
        for j, rows in enumerate(events(x[a], x[b], n)):
            yes = (rows & y).bit_count()
            no = rows.bit_count() - yes
            errors += no if yes > no else yes
            if yes > no:
                table |= 1 << j
        proposal = errors, a, b, table
        if best is None or proposal < best:
            best = proposal
    errors, a, b, table = best
    return dict(pair=[a, b], table=table, mistakes=errors)


def fit(inputs, targets, n, method, pools):
    learned = []
    for y, pool in zip(targets, pools, strict=True):
        candidates = shortlist(inputs, y, n, method, pool)
        decision = choose(inputs, y, n, candidates)
        # Full search is implicit. The other candidate IDs are saved for inspection.
        decision["offered"] = None if method == "full" else list(candidates)
        learned.append(decision)
    return learned


def predict(learned, inputs, n):
    a, b = learned["pair"]
    rows = events(inputs[a], inputs[b], n)
    return sum(mask for j, mask in enumerate(rows) if learned["table"] & (1 << j))


def score(learned, parents, test):
    inputs, targets = test
    exact = links = covered = 0
    mistakes = hits = 0
    for i, decision in enumerate(learned):
        if parents is not None:
            pair = tuple(decision["pair"])
            exact += pair == parents[i]
            links += len(set(pair).intersection(parents[i]))
            offered = decision["offered"]
            covered += offered is None or set(parents[i]).issubset(offered)
        mistakes += decision["mistakes"]
        prediction = predict(decision, inputs, TEST)
        decision["hits"] = TEST - (prediction ^ targets[i]).bit_count()
        hits += decision["hits"]
    return dict(exact=exact if parents else None, links=links if parents else None,
                covered=covered if parents else None, train_errors=mistakes, hits=hits)


def reference_gate(reference):
    if any(reference[t]["exact"] < 63 for t in TASKS if t != "noise"):
        raise RuntimeError("Stop. Check deterministic data and full search")
    if not .48 <= reference["noise"]["hits"] / (WIDTH * TEST) <= .52:
        raise RuntimeError("Stop. Inspect the independent control")


def decisions(scores):
    final = {task: scores[task][str(max(TRAIN))] for task in TASKS}
    a, b = final["varying"]["split"], final["varying"]["pooled"]
    return dict(easy_control=final["and"]["single"]["exact"] >= 60,
                hard_control=final["fair"]["single"]["exact"] <= 8,
                recovered=a["exact"] >= 56, predicts=a["hits"] >= .9 * WIDTH * TEST,
                gain=a["exact"] - b["exact"] >= 32)


def experiment():
    worlds, pools = generate()
    counts = {t: {str(n): {} for n in TRAIN} for t in TASKS}
    details = {t: {str(n): {} for n in TRAIN} for t in TASKS}
    signals = {}
    for t, world in worlds.items():
        x, y = world["train"]
        signals[t] = dict(x=[format(s, "0256b")[::-1] for s in x],
                          y=[format(s, "0256b")[::-1] for s in y], parents=world["parents"])

    def run(task, n, method):
        x, y = worlds[task]["train"]
        fitted = fit([subset(v, n) for v in x], [subset(v, n) for v in y], n, method, pools)
        metrics = score(fitted, worlds[task]["parents"], worlds[task]["test"])
        counts[task][str(n)][method] = metrics
        details[task][str(n)][method] = fitted
        return metrics

    reference_gate({t: run(t, max(TRAIN), "full") for t in TASKS})
    for t, n, m in itertools.product(TASKS, TRAIN, METHODS):
        if m not in counts[t][str(n)]:
            run(t, n, m)
    gates = decisions(counts)
    summary = dict(seed=SEED, receivers=WIDTH, training_rows=TRAIN, test_rows=TEST,
                   pair_trials=dict(single=1, random=28, pooled=28, split=28, full=2016),
                   counts=counts, gates=gates, passed=all(gates.values()))
    return summary, dict(signals=signals, models=details)


def serialize(summary, evidence):
    report = Path(__file__).with_name("hidden_neighbors.html.in").read_text(encoding="utf-8")
    compact = lambda x: json.dumps(x, separators=(",", ":"))
    html = report.replace("__DATA__", compact(dict(summary=summary, **evidence)))
    files = {"summary.json": json.dumps(summary, indent=2) + "\n",
             "evidence.json": compact(evidence) + "\n", "comparison.html": html}
    payload = {name: value.encode("utf-8") for name, value in files.items()}
    payload["SHA256SUMS"] = "".join(f"{hashlib.sha256(b).hexdigest()}  {name}\n"
                                     for name, b in payload.items()).encode("ascii")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--out", type=Path)
    actions.add_argument("--verify", type=Path)
    args = parser.parse_args()
    summary, evidence = experiment()
    files = serialize(summary, evidence)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, body in files.items():
            (args.out / name).write_bytes(body)
        print("Saved", args.out)
    else:
        for name, body in files.items():
            if (args.verify / name).read_bytes() != body:
                raise RuntimeError(f"Different bytes in {name}")
        print("Reproduced all output files exactly in memory.")
    for task in TASKS:
        print(task, summary["counts"][task][str(max(TRAIN))])
    print("Go" if summary["passed"] else "Stop", summary["gates"])


if __name__ == "__main__":
    main()
