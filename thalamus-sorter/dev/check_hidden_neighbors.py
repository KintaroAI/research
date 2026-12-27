"""Audit ts-00029 saved tables and totals one input row at a time."""

import json
from pathlib import Path
import sys

from hidden_neighbors import METHODS, TASKS, TEST, TRAIN, WIDTH, generate


def rows(channels, n):
    columns = [f"{value:0{n}b}"[::-1] for value in channels]
    return list(zip(*[list(map(int, column)) for column in columns], strict=True))


def recount(directory):
    summary = json.loads((directory / "summary.json").read_text())
    evidence = json.loads((directory / "evidence.json").read_text())
    worlds, _ = generate()
    decisions = 0
    for task in TASKS:
        source = worlds[task]
        test_x, test_y = (rows(group, TEST) for group in source["test"])
        train_x, train_y = (rows(group, max(TRAIN)) for group in source["train"])
        parents = source["parents"]
        signals = evidence["signals"][task]
        for name, matrix in (("x", train_x), ("y", train_y)):
            if signals[name] != ["".join(map(str, col)) for col in zip(*matrix)]:
                raise ValueError(f"{task} display history does not match")
        for n in TRAIN:
            take = [i for i in range(max(TRAIN)) if i % (max(TRAIN) // 2) < n // 2]
            for method in METHODS:
                models = evidence["models"][task][str(n)][method]
                covered = exact = links = hits = errors = 0
                for cell, model in enumerate(models):
                    a, b = model["pair"]
                    pool = model["offered"] or list(range(WIDTH))
                    if a >= b or a not in pool or b not in pool:
                        raise ValueError(f"Pair outside candidate pool at {cell}")
                    truth = [[0, 0] for _ in range(4)]
                    for t in take:
                        x = train_x[t]
                        truth[2 * x[a] + x[b]][train_y[t][cell]] += 1
                    table = [int(positive > negative) for negative, positive in truth]
                    if table != list(map(int, f'{model["table"]:04b}'[::-1])):
                        raise ValueError(f"Majority table mismatch at {cell}")
                    err = sum(min(pair) for pair in truth)
                    hit = sum(table[2 * x[a] + x[b]] == y[cell] for x, y in zip(test_x, test_y))
                    if (err, hit) != (model["mistakes"], model["hits"]):
                        raise ValueError(f"Score mismatch at {cell}")
                    if parents is not None:
                        if list(parents[cell]) != signals["parents"][cell]:
                            raise ValueError(f"Displaying wrong parent IDs at {cell}")
                        real = set(parents[cell])
                        covered += real <= set(pool)
                        exact += {a, b} == real
                        links += len(real & {a, b})
                    errors += err
                    hits += hit
                    decisions += TEST
                if parents is None:
                    exact = covered = links = None
                expected = dict(exact=exact, covered=covered, links=links, train_errors=errors, hits=hits)
                if expected != summary["counts"][task][str(n)][method]:
                    raise ValueError(f"Bad total for {task}, {n}, {method}")
    print(f"Checked all {decisions:,} test outputs from learned tables.")


if __name__ == "__main__":
    recount(Path(sys.argv[1]))
