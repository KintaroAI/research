"""Check ts-00030 from saved models using scalar predictions and flip events."""

import json
from pathlib import Path
import sys

from check_hidden_neighbors import rows
from unknown_timing import METHODS, N, SEEDS, TEST, WIDTH, recordings


def flip_trains(matrix):
    return [[a != b for a, b in zip(channel, channel[1:])] for channel in zip(*matrix)]


def recount(directory):
    summary = json.loads((directory / "summary.json").read_text())
    evidence = json.loads((directory / "evidence.json").read_text())
    checked = rankings = 0
    for seed in SEEDS:
        saved = evidence[str(seed)]
        run = summary["runs"][str(seed)]
        for key, record in recordings(seed).items():
            details = saved["records"][key]
            if details["row_ids"] != list(record.row_ids):
                raise ValueError("Observation order mismatch")
            if record.parents and saved["parents"] != list(map(list, record.parents)):
                raise ValueError("Parent mismatch")
            if record.regime:
                states = run["regimes"][key]
                switches = sum(a != b for a, b in zip(states, states[1:]))
                if states != record.regime or run["switches"][key] != switches:
                    raise ValueError("Timing mismatch")
            x = rows(record.inputs, N)
            y = rows(record.results, N)
            test_x, test_y = (rows(columns, TEST) for columns in record.test)
            dx, dy = flip_trains(x), flip_trains(y)
            for method in METHODS:
                links = covered = exact = hits = mistakes = 0
                for i, m in enumerate(details["models"][method]):
                    a, b = m["pair"]
                    pool = m["offered"]
                    if len(set(pool)) != 8 or a >= b or a not in pool or b not in pool:
                        raise ValueError("Wrong search budget")
                    if method == "persist":
                        # This implementation never computes agreement of sender and
                        # receiver values. It compares whether both flipped together.
                        scores = [sum(u == v for u, v in zip(ch, dy[i])) for ch in dx]
                        ranked = sorted(range(WIDTH), key=lambda j: (-scores[j], j))
                        if ranked[:8] != pool:
                            raise ValueError("Flip score gives different candidates")
                        rankings += 1
                    counts = [[0, 0] for _ in range(4)]
                    for sender, target in zip(x, y):
                        counts[2 * sender[a] + sender[b]][target[i]] += 1
                    table = [int(pos > neg) for neg, pos in counts]
                    if table != [int(t) for t in f'{m["table"]:04b}'[::-1]]:
                        raise ValueError("Bad local table")
                    err = sum(min(c) for c in counts)
                    hit = sum(table[2 * s[a] + s[b]] == t[i] for s, t in zip(test_x, test_y))
                    if hit != m["hits"] or err != m["mistakes"]:
                        raise ValueError("Scoring mismatch")
                    checked += TEST
                    hits += hit
                    mistakes += err
                    if record.parents:
                        actual = set(record.parents[i])
                        links += len(actual & {a, b})
                        covered += actual <= set(pool)
                        exact += actual == {a, b}
                if not record.parents:
                    covered = links = exact = None
                totals = dict(links=links, covered=covered, exact=exact,
                              hits=hits, train_errors=mistakes)
                if run["counts"][key][method] != totals:
                    raise ValueError(f"Mismatch at {seed} {key} {method}")
    print(f"Checked {checked:,} test predictions and {rankings:,} streaming shortlists.")


if __name__ == "__main__":
    recount(Path(sys.argv[1]))
