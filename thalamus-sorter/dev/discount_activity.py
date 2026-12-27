"""ts-00033. Require a pair to add information beyond the other senders' activity."""

import argparse
import hashlib
import json
from pathlib import Path
import random

import hidden_neighbors as hn
import refuse_links as rl

SEEDS, TASKS, SOURCES = rl.SEEDS, rl.TASKS, rl.SOURCES
N, V, TEST, WIDTH, CELLS = rl.N, rl.VALIDATE, rl.TEST, rl.WIDTH, rl.CELLS

# Digests of the ts-00032 evidence, retaining only each receiver's training fields
# (pair, table, mistakes, offered, constant, trace, gain, keep). Test scores are excluded.
TRAINING_DIGEST = {
    31001: "2e3f6ec778d01d1cda8d50eb1601c0f906dd46dcd4440bc918bb105c690ee41b",
    31002: "56ff36b040fd31c44519dd5f79711101c667f207ea57636382caab90679b8c84",
}


def training_check(seed, old):
    raw = json.dumps(old, sort_keys=True, separators=(",", ":"))
    if hashlib.sha256(raw.encode()).hexdigest() != TRAINING_DIGEST[seed]:
        raise RuntimeError("Previous gate does not reproduce ts-00032 training decisions")


def population(x, n):
    """One shared count per row, before subtracting a receiver's proposed sources."""
    return [sum((ch >> t) & 1 for ch in x) for t in range(n)]


def others(totals, x, pair):
    a, b = pair
    if a == b:
        raise ValueError("A proposal requires two distinct senders")
    return [total - ((x[a] >> t) & 1) - ((x[b] >> t) & 1) for t, total in enumerate(totals)]


def high(counts):
    return sum(1 << t for t, c in enumerate(counts) if 2*c > WIDTH-2)


def majority_table(counts, y, fallback):
    on = high(counts)
    off = on ^ ((1 << len(counts))-1)
    output = []
    for mask in (off, on):
        margin = 2*(y & mask).bit_count() - mask.bit_count()
        output.append(int(margin > 0) if margin else fallback)
    return output


def predict(table, counts):
    on = high(counts)
    off = on ^ ((1 << len(counts))-1)
    return off * table[0] + on * table[1]


def bits(word, n):
    return f"{word:0{n}b}"[::-1]


def add_check(model, x, y, totals, vx, vy, validation_totals):
    """Only training data enter this check. The original fallback stays constant."""
    pair = model["pair"]
    lookup = majority_table(others(totals, x, pair), y, model["constant"])
    background = others(validation_totals, vx, pair)
    comparison = predict(lookup, background)
    proposal = hn.predict(model, vx, V)
    errors = (proposal ^ vy).bit_count()
    gain = (comparison ^ vy).bit_count() - errors
    changed = dict(model, previous=model["keep"], keep=model["keep"] and gain >= rl.MARGIN,
                   table_bg=lookup, activity=background, gain_bg=gain,
                   pair_bits=bits(proposal, V), target_bits=bits(vy, V))
    if changed["keep"] and not model["keep"]:
        raise RuntimeError("The second check promoted a rejected proposal")
    return changed


def prepare(seed):
    fit, validation, parents = rl.training(seed)
    old, revised = {}, {}
    for task in TASKS:
        x, y = fit[task]
        vx, vy = validation[task]
        totals, checks = population(x, N), population(vx, V)
        old[task], revised[task] = {}, {}
        for src in SOURCES:
            bank = rl.learn(x, y[src], vx, vy[src])
            old[task][src] = bank
            revised[task][src] = [
                add_check(m, x, target, totals, vx, check, checks)
                for m, target, check in zip(bank, y[src], vy[src], strict=True)
            ]
    training_check(seed, old)
    return old, revised, parents


def fresh(seed):
    rng = random.Random(f"ts33-fair-{seed}")

    def draw():
        return hn.pack([rng.getrandbits(WIDTH) for _ in range(TEST)], WIDTH)

    return draw(), draw()


def gates(before, after):
    checks = rl.checks(after)
    old, new = (data["common"]["hidden"] for data in (before, after))
    checks["common"]["extra_refusals"] = old["accepted"] - new["accepted"] >= 24
    checks["common"]["gain"] = 100*(new["deployed"] - old["deployed"]) >= 8*TEST*CELLS
    return checks


def experiment():
    frozen = {seed: prepare(seed) for seed in SEEDS}
    runs, evidence = {}, {}
    for seed, (old, revised, parents) in frozen.items():
        x, hidden = fresh(seed)
        before, after, details = {}, {}, {}
        for task in TASKS:
            y = rl.responses(x, hidden, parents, task)
            before[task], after[task], details[task] = {}, {}, {}
            for src in SOURCES:
                wiring = parents if src == "visible" else None
                before[task][src], _ = rl.evaluate(old[task][src], x, y[src], wiring)
                after[task][src], details[task][src] = rl.evaluate(revised[task][src], x, y[src], wiring)
        runs[str(seed)] = dict(before=before, after=after, checks=gates(before, after))
        evidence[str(seed)] = dict(parents=parents, models=details)
    passed = all(all(flags.values()) for r in runs.values() for flags in r["checks"].values())
    summary = dict(train=N, validation=V, test=TEST, senders=WIDTH, receivers=CELLS,
                   margin=rl.MARGIN, runs=runs, passed=passed)
    return summary, evidence


def artifacts(summary, evidence):
    template = Path(__file__).with_name("discount_activity.html.in").read_text(encoding="utf-8")
    compact = json.dumps(evidence, separators=(",", ":"))
    html = template.replace("__SCORES__", json.dumps(summary)).replace("__EVIDENCE__", compact)
    files = {"summary.json": (json.dumps(summary, indent=2)+"\n").encode(),
             "evidence.json": (compact+"\n").encode(), "comparison.html": html.encode()}
    files["SHA256SUMS"] = "".join(f"{hashlib.sha256(v).hexdigest()}  {k}\n"
                                   for k, v in files.items()).encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_mutually_exclusive_group(required=True)
    commands.add_argument("--out", type=Path)
    commands.add_argument("--verify", type=Path)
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
        print(seed, run["checks"])
    print("Go" if summary["passed"] else "Stop")


if __name__ == "__main__":
    main()
