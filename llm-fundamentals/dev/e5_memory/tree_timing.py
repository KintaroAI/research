"""Fixed snapshots, two real bridge queries and interleaved CPU timing."""
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

from memory_eval.probes import build
from .audit import require, save
from .flat import Flat, cache
from .tree import Tree


def arrays(system):
    size = system.keys.nbytes + system.owners.nbytes
    if isinstance(system, Tree):
        # The last array of tie IDs aliases order. No double charging.
        size += system.order.nbytes + sum(t.nbytes for t in system.first[:-1])
        size += sum(index.nbytes + vectors.nbytes for index, vectors in system.path)
    return size


def measure(bank, size):
    case, = build("bridges", size, 610)
    systems = {"Flat":Flat(bank), "Group":Tree(bank, "Group"), "Time":Tree(bank, "Time")}
    results = {}
    for name, system in systems.items():
        for text in case.records:
            system.observe(text)
        system.flush()
        replies = [system.ask(q.text, 4) for q in case.queries]
        require(len(system.keys) == size and len(replies) == 2, size)
        results[name] = dict(bytes=arrays(system), replies=replies, us=[])
    rng = np.random.default_rng(613)
    for i in range(110):
        for qidx, q in enumerate(case.queries):
            for name in rng.permutation(list(systems)):
                system = systems[name]
                t = perf_counter_ns()
                reply = system.ask(q.text, 4)
                elapsed = (perf_counter_ns() - t) / 1000
                require(reply == results[name]["replies"][qidx], "timing changed retrieval")
                if i >= 10:
                    results[name]["us"].append(elapsed)
    for name, row in results.items():
        row["p50_us"], row["p95_us"] = np.percentile(row["us"], [50, 95]).tolist()
        print(size, name, row["bytes"], row["replies"][0]["reads"], row["p50_us"], row["p95_us"])
    return results


if __name__ == "__main__":
    bank = cache(os.environ["E5_CACHE"])
    results = {n:measure(bank, n) for n in (16, 256, 4096)}
    save(Path(sys.argv[1])/"timing.json", results)
