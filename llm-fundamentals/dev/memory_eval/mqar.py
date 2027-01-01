"""Zoology-style single-pass MQAR, adapted to a notebook by grouping token pairs.

An imported record can contain the actual upstream inputs and aligned labels.
A bijection to ASCII words preserves token identity for the journal's term index.
"""
import json
import random

from .schema import Case, Query


def word(i):
    # The trailing x also prevents the notebook's plural stripping from aliasing IDs.
    digits = ""
    while True:
        i, d = divmod(i, 26)
        digits += chr(97 + d)
        if not i:
            return "tok" + digits + "x"


def convert(name, inputs, labels, num_kv_pairs):
    n = num_kv_pairs
    if (type(n) is not int or n < 1 or len(inputs) % 2 or len(inputs) < 4*n
            or len(labels) != len(inputs) or any(type(t) is not int or t < 0 for t in inputs)
            or any(type(t) is not int for t in labels)):
        raise ValueError("invalid MQAR shape or tokens")
    pairs = list(zip(inputs[::2], inputs[1::2]))
    table = {key: (i, val) for i, (key, val) in enumerate(pairs[:n], 1)}
    values = inputs[1:2*n:2]
    if len(table) != n or min(table) < 1 or len(set(values)) != n or max(table) >= min(values):
        raise ValueError("expected distinct positive MQAR keys below distinct values")
    queries = []
    for t, label in enumerate(labels):
        if label == -100:
            continue
        if t % 2 or t < 2*n or inputs[t] not in table:
            raise ValueError("unexpected MQAR query")
        source, value = table.pop(inputs[t])
        if value != label:
            raise ValueError("label disagrees with the original binding")
        queries.append(Query(word(inputs[t]), t//2, (source,), (word(value),), "binding"))
    if table:
        raise ValueError("MQAR keys must each be queried once")
    return Case(name, tuple(word(a) + " " + word(b) for a, b in pairs), tuple(queries))


def generate(size, seed):
    """Sample the same task distribution with a local PRNG. Never use gold as filler."""
    rng = random.Random(seed)
    vocab, n = max(8192, size*4), 8
    keys = rng.sample(range(1, vocab//2), n)
    values = rng.sample(range(vocab//2, vocab), n)
    inputs = [i for pair in zip(keys, values) for i in pair]
    labels = [-100]*(size*2)
    # Weighted sampling without replacement, p(i) proportional to (1+i)^(-0.99).
    slots = list(range(n, size))
    chosen = []
    weights = [(i-n+1)**(-0.99) for i in slots]
    for _ in keys:
        i = rng.choices(range(len(slots)), weights=weights)[0]
        chosen.append(slots.pop(i))
        weights.pop(i)
    inputs += [rng.randrange(vocab) for _ in range((size-n)*2)]
    for key, value, i in zip(keys, values, chosen):
        inputs[2*i], labels[2*i] = key, value
    return convert(f"mqar-{seed}-{size}", inputs, labels, n)


def load(path):
    with path.open(encoding="utf-8") as stream:
        for i, line in enumerate(stream, 1):
            try:
                r = json.loads(line)
                yield convert(f"mqar-row-{i}", r["inputs"], r["labels"], r["num_kv_pairs"])
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError(f"{path}:{i}: {e}") from e
