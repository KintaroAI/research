"""ts-00031. Match distractor marginals while changing their timing."""

import argparse
import hashlib
from itertools import groupby
import json
from pathlib import Path
import random

import hidden_neighbors as hn
import unknown_timing as ut

SEEDS = (31001, 31002)
RULES = ("and", "xor")
METHODS = ("level", "raw", "centered")
WIDTH, CELLS = 64, 32
N, TEST = ut.N, hn.TEST


def blocks(states):
    start = 0
    for _, group in groupby(states):
        width = len(list(group))
        yield start, width
        start += width


def slow(channel, states, rng):
    """One randomly rotated run of ones inside each regime, preserving each count."""
    out = 0
    for start, width in blocks(states):
        mask = (1 << width) - 1
        count = ((channel >> start) & mask).bit_count()
        arc = (1 << count) - 1
        offset = rng.randrange(width)
        out |= (((arc << offset) | (arc >> (width - offset))) & mask) << start
    return out


def guard(ordinary, delayed, states, decoys):
    for i, (a, b) in enumerate(zip(ordinary, delayed, strict=True)):
        if i not in decoys and a != b:
            raise RuntimeError("Real input changed")
        for start, width in blocks(states):
            mask = ((1 << width) - 1) << start
            if (a & mask).bit_count() != (b & mask).bit_count():
                raise RuntimeError("Within-regime count changed")


def flip_flags(channel):
    return (channel ^ (channel >> 1)) & ((1 << (N - 1)) - 1)


def collection(seed):
    rng = random.Random(seed)
    anonymous = rng.sample(range(WIDTH), WIDTH)
    ring, decoys = anonymous[:CELLS], sorted(anonymous[CELLS:])
    parents = [tuple(sorted(pair)) for pair in zip(ring, ring[1:] + ring[:1])]
    rng.shuffle(parents)

    def uniform():
        return rng.getrandbits(WIDTH)

    def senders(states):
        rows = [uniform() & uniform() if bit == "0" else uniform() | uniform() for bit in states]
        return hn.pack(rows, WIDTH)

    def receivers(inputs, rule):
        if rule == "and":
            return tuple(inputs[a] & inputs[b] for a, b in parents)
        return tuple(inputs[a] ^ inputs[b] for a, b in parents)

    held = hn.pack([uniform() for _ in range(TEST)], WIDTH)
    invisible = hn.pack([uniform() for _ in range(TEST)], WIDTH)
    records = {}
    for rule in RULES:
        states = "0" * N if rule == "and" else ut.timing(rng, 50, 16)
        x = senders(states)
        ghost = senders(states)
        altered = tuple(slow(value, states, rng) if i in decoys else value
                        for i, value in enumerate(x))
        guard(x, altered, states, decoys)
        records[rule] = dict(states=states, inputs={"ordinary": x, "slow": altered},
                             results={"visible": receivers(x, rule), "hidden": receivers(ghost, rule)},
                             test={"visible": (held, receivers(held, rule)),
                                   "hidden": (held, receivers(invisible, rule))})
    return records, parents, decoys


def strengths(inputs, y, method):
    if method == "level":
        return [abs(hn.pearson(x, y, N)) for x in inputs]
    if method == "raw":
        return [ut.persistence(x, y, N) for x in inputs]
    if method == "centered":
        flags = flip_flags(y)
        return [hn.pearson(flip_flags(x), flags, N - 1) for x in inputs]
    raise ValueError(method)


def fit(inputs, results, method):
    """Only the paired histories enter. The simulator's wiring is for scoring alone."""
    models = []
    for y in results:
        scores = strengths(inputs, y, method)
        chosen = sorted(range(len(inputs)), key=lambda i: (-scores[i], i))[:8]
        model = hn.choose(inputs, y, N, sorted(chosen))
        model["offered"] = chosen
        models.append(model)
    return models


def gates(counts):
    def arm(rule, condition, method):
        return counts[rule]["visible"][condition][method]

    before = arm("and", "ordinary", "raw")
    after = arm("and", "slow", "raw")
    fixed = arm("and", "slow", "centered")
    raw_xor = arm("xor", "slow", "raw")
    fixed_xor = arm("xor", "slow", "centered")
    total = CELLS * TEST
    return {
        "ordinary_and": before["exact"] >= 28,
        "slow_and_confound": after["exact"] <= 8,
        "centered_and": fixed["exact"] >= 28 and fixed["hits"] >= .95 * total,
        "and_gain": fixed["exact"] >= after["exact"] + 16,
        "xor_transfer": (fixed_xor["exact"] >= max(28, raw_xor["exact"] - 4)
                         and fixed_xor["hits"] >= .90 * total),
        "hidden_and": all(d["hits"] <= .77 * total
                          for c in counts["and"]["hidden"].values() for d in c.values()),
        "hidden_xor": all(.48 * total <= d["hits"] <= .52 * total
                          for c in counts["xor"]["hidden"].values() for d in c.values()),
    }


def histories(channels):
    return [f"{channel:0{N}b}"[::-1] for channel in channels]


def experiment():
    summary = dict(rows=N, test_rows=TEST, senders=WIDTH, cells=CELLS, runs={})
    evidence = {}
    for seed in SEEDS:
        records, parents, decoys = collection(seed)
        counts, signals = {}, {}
        for rule, record in records.items():
            counts[rule] = {}
            signals[rule] = {
                "states": record["states"],
                "inputs": {k: histories(v) for k, v in record["inputs"].items()},
                "results": {k: histories(v) for k, v in record["results"].items()},
                "models": {},
            }
            for source, results in record["results"].items():
                wiring = parents if source == "visible" else None
                counts[rule][source] = {}
                signals[rule]["models"][source] = {}
                for condition, inputs in record["inputs"].items():
                    scores, learned = {}, {}
                    for method in METHODS:
                        bank = fit(inputs, results, method)
                        metrics = hn.score(bank, wiring, record["test"][source])
                        metrics["decoy_slots"] = sum(i in decoys for m in bank for i in m["offered"])
                        metrics["decoy_links"] = sum(i in decoys for m in bank for i in m["pair"])
                        scores[method], learned[method] = metrics, bank
                    counts[rule][source][condition] = scores
                    signals[rule]["models"][source][condition] = learned
        summary["runs"][str(seed)] = dict(counts=counts, gates=gates(counts))
        evidence[str(seed)] = dict(parents=parents, decoys=decoys, signals=signals)
    summary["passed"] = all(all(run["gates"].values()) for run in summary["runs"].values())
    return summary, evidence


def artifacts(summary, evidence):
    template = Path(__file__).with_name("slow_decoys.html.in").read_text(encoding="utf-8")
    encoded = json.dumps(evidence, separators=(",", ":"))
    html = template.replace("__SCORES__", json.dumps(summary)).replace("__HISTORIES__", encoded)
    files = {"summary.json": (json.dumps(summary, indent=2) + "\n").encode(),
             "evidence.json": (encoded + "\n").encode(), "comparison.html": html.encode()}
    files["SHA256SUMS"] = "".join(f"{hashlib.sha256(raw).hexdigest()}  {name}\n"
                                   for name, raw in files.items()).encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--out", type=Path)
    actions.add_argument("--verify", type=Path)
    args = parser.parse_args()
    summary, evidence = experiment()
    files = artifacts(summary, evidence)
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
    for seed, run in summary["runs"].items():
        print(seed, run["gates"])
    print("Go" if summary["passed"] else "Stop")


if __name__ == "__main__":
    main()
