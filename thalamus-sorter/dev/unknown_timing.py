"""ts-00030. Compare five anonymous edge selectors at equal joint-table cost."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random

import hidden_neighbors as hn

SEEDS = (30001, 30002)
WIDTH, TEST = hn.WIDTH, hn.TEST
N = 512
LENGTHS = (4, 16, 64, 128)
DUTIES = (50, 75)
CONTROLS = ("and", "fair", "noise")
WINDOWS = (8, 32, 128)
METHODS = ("pool", "w8", "w32", "w128", "persist")


@dataclass(frozen=True)
class Recording:
    inputs: tuple
    results: tuple
    test: tuple
    parents: list | None
    row_ids: tuple
    regime: str


def durations(rng, base, runs):
    """Add paired, even displacements while keeping the number of dense rows exact."""
    values = []
    for _ in range(runs // 2):
        delta = 0 if base == 2 else 2 * rng.randint(1, max(1, base // 6))
        values.extend([base - delta, base + delta])
    rng.shuffle(values)
    return values


def timing(rng, duty, length):
    """A circular schedule with every change between fixed window boundaries."""
    runs = N // (2 * length)
    dense = 2 * length * duty // 100
    lows = durations(rng, 2 * length - dense, runs)
    highs = durations(rng, dense, runs)
    raw = "".join("0" * a + "1" * b for a, b in zip(lows, highs, strict=True))
    offset = rng.randrange(1, N, 2)
    return raw[offset:] + raw[:offset]


def recordings(seed):
    rng = random.Random(seed)
    ring = rng.sample(range(WIDTH), WIDTH)
    parents = [tuple(sorted(pair)) for pair in zip(ring, ring[1:] + ring[:1])]
    rng.shuffle(parents)

    def draw():
        return rng.getrandbits(WIDTH)

    def outcomes(row, rule):
        if rule == "noise":
            return draw()
        values = [(row >> j) & 1 for j in range(WIDTH)]
        if rule == "and":
            return sum((values[i] & values[j]) << k for k, (i, j) in enumerate(parents))
        return sum((values[i] ^ values[j]) << k for k, (i, j) in enumerate(parents))

    held = [draw() for _ in range(TEST)]
    fair = [draw() for _ in range(N)]
    new_x = hn.pack(held, WIDTH)
    tests = {rule: (new_x, hn.pack([outcomes(x, rule) for x in held], WIDTH))
             for rule in CONTROLS}
    unique = list(held + fair)
    streams = {}

    def add(name, x, y, order, rule, states=""):
        streams[name] = Recording(hn.pack([x[i] for i in order], WIDTH),
                                  hn.pack([y[i] for i in order], WIDTH), tests[rule],
                                  None if rule == "noise" else parents, tuple(order), states)

    for rule in CONTROLS:
        results = [outcomes(x, rule) for x in fair]
        add(rule, fair, results, range(N), rule)
        add(rule + "-shuffle", fair, results, rng.sample(range(N), N), rule)

    for duty in DUTIES:
        low = N * (100 - duty) // 100
        x = [draw() & draw() for _ in range(low)] + [draw() | draw() for _ in range(N - low)]
        unique.extend(x)
        y = [outcomes(row, "fair") for row in x]
        for length in LENGTHS:
            states = timing(rng, duty, length)
            ids = {"0": iter(range(low)), "1": iter(range(low, N))}
            order = [next(ids[density]) for density in states]
            add(f"{duty}-{length}", x, y, order, "fair", states)
        order = rng.sample(range(N), N)
        states = "".join("0" if i < low else "1" for i in order)
        add(f"{duty}-shuffle", x, y, order, "fair", states)

    if len(set(unique)) != len(unique):
        raise RuntimeError("Duplicate source row across distinct samples")
    return streams


def changes(bits, n):
    return ((bits ^ (bits >> 1)) & ((1 << (n - 1)) - 1)).bit_count()


def persistence(x, y, n):
    """Fraction of adjacent observations where the agreement bit stayed the same."""
    return (n - 1 - changes(x ^ y, n)) / (n - 1)


def split_columns(channels, n, width):
    mask = (1 << width) - 1
    return [tuple((c >> shift) & mask for shift in range(0, n, width)) for c in channels]


def adaptive_inputs(inputs, results, method):
    """Score from histories only. No simulator data, test outcomes or regime IDs."""
    if method == "pool":
        return [[abs(hn.pearson(x, y, N)) for x in inputs] for y in results]
    if method == "persist":
        return [[persistence(x, y, N) for x in inputs] for y in results]
    width = int(method[1:])
    if width not in WINDOWS:
        raise ValueError(method)
    senders = split_columns(inputs, N, width)
    receivers = split_columns(results, N, width)
    return [[sum(abs(hn.pearson(x, y, width)) for x, y in zip(xs, ys)) / len(xs)
             for xs in senders] for ys in receivers]


def fit(inputs, results, method):
    matrix = adaptive_inputs(inputs, results, method)
    models = []
    for target, scores in zip(results, matrix, strict=True):
        chosen = sorted(range(len(inputs)), key=lambda j: (-scores[j], j))[:8]
        decision = hn.choose(inputs, target, N, sorted(chosen))
        decision["offered"] = chosen
        models.append(decision)
    return models


def control_gate(counts):
    for rule in CONTROLS:
        for key in (rule, rule + "-shuffle"):
            if rule == "noise":
                if not all(.48 <= d["hits"] / (WIDTH * TEST) <= .52
                           for d in counts[key].values()):
                    raise RuntimeError("Inspect independent results")
            for method in ("pool", "persist"):
                exact = counts[key][method]["exact"]
                if rule == "and" and exact < 60:
                    raise RuntimeError("Inspect AND control")
                if rule == "fair" and exact > 8:
                    raise RuntimeError("Inspect fair XOR control")


def gates(counts):
    result = {}
    for duty in DUTIES:
        result[str(duty)] = {}
        for method in ("persist", "w32"):
            passing = []
            for length in LENGTHS:
                rows = counts[f"{duty}-{length}"]
                observed = rows[method]
                baseline = rows["pool"]["exact"]
                shuffled = counts[f"{duty}-shuffle"][method]["exact"]
                score = observed["exact"]
                margin = score >= max(baseline, shuffled) + 32 if duty == 50 else score >= baseline - 8
                if score >= 48 and observed["hits"] >= .85 * WIDTH * TEST and margin:
                    passing.append(length)
            result[str(duty)][method] = passing
    return result


def one_seed(seed):
    streams = recordings(seed)
    counts, detail = {}, {}
    pooled = {}

    def run(key):
        rec = streams[key]
        models = {m: fit(rec.inputs, rec.results, m) for m in METHODS}
        counts[key] = {m: hn.score(banks, rec.parents, rec.test) for m, banks in models.items()}
        group = key.split("-")[0]
        if pooled.setdefault(group, models["pool"]) != models["pool"]:
            raise RuntimeError(f"Reordering affected the pooled model for {group}")
        detail[key] = dict(row_ids=rec.row_ids, models=models)

    for rule in CONTROLS:
        run(rule)
        run(rule + "-shuffle")
    control_gate(counts)
    for duty in DUTIES:
        for tag in ("shuffle", *LENGTHS):
            run(f"{duty}-{tag}")

    states = {k: r.regime for k, r in streams.items() if r.regime}
    boundaries = {k: sum(a != b for a, b in zip(v, v[1:])) for k, v in states.items()}
    summary = dict(counts=counts, regimes=states, switches=boundaries, passing=gates(counts))
    return summary, dict(parents=streams["fair"].parents, records=detail)


def experiment():
    results, evidence = {}, {}
    for seed in SEEDS:
        summary, details = one_seed(seed)
        results[str(seed)], evidence[str(seed)] = summary, details
    decision = {m: all(len(r["passing"][str(d)][m]) >= 3 for d in DUTIES for r in results.values())
                for m in ("persist", "w32")}
    return dict(receivers=WIDTH, training=N, held_out=TEST, pair_trials=28, methods=METHODS,
                runs=results, passed=decision), evidence


def artifacts(summary, evidence):
    template = Path(__file__).with_name("unknown_timing.html.in").read_text(encoding="utf-8")
    html = template.replace("__SUMMARY__", json.dumps(summary, separators=(",", ":")))
    contents = dict(summary=json.dumps(summary, indent=2) + "\n",
                    evidence=json.dumps(evidence, separators=(",", ":")) + "\n")
    payload = {k + ".json": v.encode("utf-8") for k, v in contents.items()}
    payload["comparison.html"] = html.encode("utf-8")
    payload["SHA256SUMS"] = "".join(f"{hashlib.sha256(data).hexdigest()}  {name}\n"
                                     for name, data in payload.items()).encode("ascii")
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--verify", type=Path)
    args = parser.parse_args()
    summary, evidence = experiment()
    files = artifacts(summary, evidence)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, data in files.items():
            (args.out / name).write_bytes(data)
        print("Saved", args.out)
    else:
        for name, data in files.items():
            if (args.verify / name).read_bytes() != data:
                raise RuntimeError("Reproduction mismatch in " + name)
        print("Reproduced every output byte.")
    for s, run in summary["runs"].items():
        print(s, run["passing"])
    print("Across both duties and both seeds", summary["passed"])


if __name__ == "__main__":
    main()
