"""Recompute the score, selection, training contest and all held-out predictions."""

import itertools
import json
import math
from pathlib import Path
import sys

from check_hidden_neighbors import rows
from slow_decoys import CELLS, METHODS, N, RULES, SEEDS, TEST, WIDTH, collection


def flips(channel):
    return bytes(a != b for a, b in zip(channel, channel[1:]))


def scalar_scores(x, y):
    """Compare changes against the match count expected under independence."""
    dx, dy = flips(x), flips(y)
    p, q = sum(dx) / len(dx), sum(dy) / len(dy)
    observed = sum(a == b for a, b in zip(dx, dy)) / len(dx)
    expected = p * q + (1-p) * (1-q)
    norm = 2 * math.sqrt(p * q * (1-p) * (1-q))
    centered = (observed - expected) / norm if norm else 0
    a, b = sum(x) / N, sum(y) / N
    xy = sum(i*j for i, j in zip(x, y)) / N
    denom = math.sqrt(a * (1-a) * b * (1-b))
    return dict(raw=observed, centered=centered, level=abs(xy-a*b)/denom if denom else 0)


def contest(x, y, pool):
    best = None
    for a, b in itertools.combinations(sorted(pool), 2):
        counts = [[0, 0] for _ in range(4)]
        for first, second, result in zip(x[a], x[b], y):
            counts[first*2 + second][result] += 1
        table = [int(yes > no) for no, yes in counts]
        entry = sum(min(c) for c in counts), [a, b], table
        if best is None or entry < best:
            best = entry
    return best


def check(directory):
    summary = json.loads((directory / "summary.json").read_text())
    data = json.loads((directory / "evidence.json").read_text())
    scored = proposals = 0
    for seed in SEEDS:
        records, parents, decoys = collection(seed)
        saved = data[str(seed)]
        if (saved["parents"], saved["decoys"]) != (list(map(list, parents)), decoys):
            raise ValueError("Wrong wiring in viewer")
        for rule in RULES:
            current = records[rule]
            signals = saved["signals"][rule]
            for source in ("visible", "hidden"):
                y = [bytes(map(int, t)) for t in signals["results"][source]]
                if list(zip(*y)) != rows(current["results"][source], N):
                    raise ValueError("Receiver history mismatch")
                new, results = [rows(v, TEST) for v in current["test"][source]]
                for condition in ("ordinary", "slow"):
                    x = [bytes(map(int, t)) for t in signals["inputs"][condition]]
                    if list(zip(*x)) != rows(current["inputs"][condition], N):
                        raise ValueError("Sender history mismatch")
                    matrix = [[scalar_scores(xi, yi) for xi in x] for yi in y]
                    for method in METHODS:
                        bank = signals["models"][source][condition][method]
                        hits = errors = links = exact = covered = slots = chosen = 0
                        if len(bank) != CELLS:
                            raise ValueError("Missing cell")
                        for i, model in enumerate(bank):
                            weights = [scores[method] for scores in matrix[i]]
                            pool = model["offered"]
                            if len(set(pool)) != 8:
                                raise ValueError("Wrong pair trial budget")
                            ranked = [weights[j] for j in pool]
                            threshold = max(weights[j] for j in range(WIDTH) if j not in pool)
                            if any(a + 1e-12 < b for a, b in zip(ranked, ranked[1:] + [threshold])):
                                raise ValueError("Candidate ranking disagrees")
                            err, pair, table = contest(x, y[i], pool)
                            if (err, pair, table) != (model["mistakes"], model["pair"],
                                                       list(map(int, f'{model["table"]:04b}'[::-1]))):
                                raise ValueError("Contest disagrees")
                            a, b = pair
                            good = sum(table[2*r[a]+r[b]] == t[i] for r, t in zip(new, results))
                            if good != model["hits"]:
                                raise ValueError("Incorrect prediction count")
                            hits += good
                            errors += err
                            slots += len(set(pool).intersection(decoys))
                            chosen += len(set(pair).intersection(decoys))
                            if source == "visible":
                                links += len(set(pair).intersection(parents[i]))
                                exact += tuple(pair) == parents[i]
                                covered += set(parents[i]).issubset(pool)
                            proposals += 28
                            scored += TEST
                        if source == "hidden":
                            links = exact = covered = None
                        expected = dict(hits=hits, train_errors=errors, links=links, exact=exact,
                                        covered=covered, decoy_slots=slots, decoy_links=chosen)
                        if expected != summary["runs"][str(seed)]["counts"][rule][source][condition][method]:
                            raise ValueError("Summary mismatch")
    print(f"Checked {proposals:,} candidate tables and {scored:,} held-out predictions.")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
