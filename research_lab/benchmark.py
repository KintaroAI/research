"""Small open fixture for causal online prediction. See BENCHMARK.md for the contract."""

from __future__ import annotations

import hashlib
import json
import pickle
import random
import time
from typing import Callable, Protocol

VERSION = 1
VALUES = 8
Prefix = tuple[int, ...]
Example = tuple[Prefix, int]


class Predictor(Protocol):
    def predict(self, prefix: Prefix) -> int:
        """Predict one value in range(VALUES) before seeing the answer."""

    def learn(self, prefix: Prefix, answer: int) -> None:
        """Receive feedback once per stream example."""


class Constant:
    def predict(self, prefix):
        return 0

    def learn(self, prefix, answer):
        pass


class Lookup:
    """Memorize exact questions, optionally evicting the oldest distinct key."""

    def __init__(self, capacity=None):
        self.answers = {}
        self.capacity = capacity

    def predict(self, prefix):
        return self.answers.get(prefix, 0)

    def learn(self, prefix, answer):
        if prefix not in self.answers and len(self.answers) == self.capacity:
            del self.answers[next(iter(self.answers))]
        self.answers[prefix] = answer


class SuppliedOrder(Lookup):
    """Positive control with the order of computation built in."""

    def predict(self, prefix):
        value = prefix[0]
        for op in prefix[1:]:
            value = self.answers.get((value, op), 0)
        return value

    def learn(self, prefix, answer):
        if len(prefix) == 2:
            super().learn(prefix, answer)


def _fixture(seed: int):
    rng = random.Random(seed)
    values = range(VALUES)
    # Arrange four operations in a cycle. Require that reversing any old
    # pair changes the answer on every value, including the held-out probes.
    cycle = rng.sample(range(4), 4)
    adjacent = tuple(zip(cycle, cycle[1:] + cycle[:1]))
    while True:
        ops = [rng.sample(values, VALUES) for _ in cycle]
        if all(ops[b][ops[a][x]] != ops[a][ops[b][x]]
               for a, b in adjacent for x in values):
            break

    def pairs(routes):
        return [((x, a, b), ops[b][ops[a][x]]) for a, b in routes for x in values]

    singles = [((x, op), ops[op][x]) for op in cycle for x in values]
    old = pairs(adjacent)
    new = pairs(zip(cycle, cycle[2:] + cycle[:2]))
    unseen = pairs((b, a) for a, b in adjacent)

    def epochs(examples, count):
        return [rng.sample(examples, len(examples)) for _ in range(count)]

    stream = {
        "single": epochs(singles, 1),
        "old": epochs(old, 4),
        "new": epochs(new, 4),
        "return": epochs(old, 4),
    }
    probes = {"single": singles, "old": old, "new": new, "unseen": unseen}
    return stream, probes


def _score(examples: list[Example], model=None, snapshot=None):
    correct = 0
    for prefix, answer in examples:
        # Every probe question starts from exactly the same learner state.
        reader = model if snapshot is None else pickle.loads(snapshot)
        prediction = reader.predict(prefix)
        if type(prediction) is not int or not 0 <= prediction < VALUES:
            raise ValueError(f"Expected an integer prediction in [0, {VALUES})")
        correct += prediction == answer
        if snapshot is None:
            model.learn(prefix, answer)
    return {"correct": correct, "total": len(examples), "accuracy": correct / len(examples)}


def _evaluate(factory, stream, probes):
    model = factory()
    online, frozen = {}, {}
    peak_bytes = len(pickle.dumps(model, protocol=4))
    elapsed = 0
    for phase, epochs in stream.items():
        online[phase] = []
        for epoch in epochs:
            start = time.perf_counter_ns()
            online[phase].append(_score(epoch, model=model))
            elapsed += time.perf_counter_ns() - start
            snapshot = pickle.dumps(model, protocol=4)
            peak_bytes = max(peak_bytes, len(snapshot))
        if phase == "old":
            frozen["before_absence"] = {"old": _score(probes["old"], snapshot=snapshot)}
        if phase in ("new", "return"):
            key = "before_return" if phase == "new" else "after_return"
            frozen[key] = {name: _score(items, snapshot=snapshot)
                           for name, items in probes.items()}

    n = sum(row["total"] for rows in online.values() for row in rows)
    cost = {
        "online_predictions": n,
        "feedback_calls": n,
        "frozen_predictions": sum(row["total"] for group in frozen.values() for row in group.values()),
        "peak_checkpoint_bytes": peak_bytes,
        "online_ns": elapsed,
    }
    return {"online": online, "frozen": frozen, "cost": cost}


def evaluate(factory: Callable[[], Predictor], seed: int = 123) -> dict:
    """Evaluate a fresh predictor on the same open fixture as the controls."""
    return _evaluate(factory, *_fixture(seed))


def run(seed: int = 123) -> dict:
    """Return JSON-ready reference scores. Only online_ns is a timing observation."""
    stream, probes = _fixture(seed)
    data = json.dumps([stream, probes], separators=(",", ":")).encode()
    controls = {
        "constant": Constant,
        "lookup_32": lambda: Lookup(capacity=32),
        "lookup_all": Lookup,
        "supplied_order": SuppliedOrder,
    }
    return {
        "version": VERSION,
        "seed": seed,
        "stream_sha256": hashlib.sha256(data).hexdigest(),
        "results": {name: _evaluate(factory, stream, probes) for name, factory in controls.items()},
    }
