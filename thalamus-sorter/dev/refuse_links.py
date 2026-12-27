"""ts-00032. Decide whether to retain a pair from its local validation record."""

import argparse
import hashlib
import json
from pathlib import Path
import random

import hidden_neighbors as hn
import slow_decoys as sd
import unknown_timing as ut

SEEDS = sd.SEEDS
TASKS = ("and", "xor", "common")
SOURCES = ("visible", "hidden")
CELLS, WIDTH, N, TEST = sd.CELLS, sd.WIDTH, sd.N, sd.TEST
VALIDATE, MARGIN = 128, 4


def schedule(task, n, rng):
    if task == "and":
        return "0" * n
    if task == "xor":
        runs = n // 32
        low, high = (ut.durations(rng, 16, runs) for _ in range(2))
        states = "".join("0"*a + "1"*b for a, b in zip(low, high, strict=True))
        offset = rng.randrange(1, n, 2)
    elif task == "common":
        states = ("0"*16 + "1"*16) * (n // 32)
        offset = rng.randrange(32)
    else:
        raise ValueError(task)
    return states[offset:] + states[:offset]


def responses(x, hidden, parents, task):
    def outputs(channels):
        if task == "xor":
            return tuple(channels[i] ^ channels[j] for i, j in parents)
        return tuple(channels[i] & channels[j] for i, j in parents)

    return dict(visible=outputs(x), hidden=outputs(hidden))


def block(task, n, parents, decoys, rng):
    """Generate the extra observations, including a shared rhythm without direct links."""
    states = schedule(task, n, rng)

    def draw(state):
        a, b = rng.getrandbits(WIDTH), rng.getrandbits(WIDTH)
        c = rng.getrandbits(WIDTH) if task == "common" else 0
        if task == "common":
            return a & b & c if state == "0" else a | b | c
        return a & b if state == "0" else a | b

    x = hn.pack([draw(s) for s in states], WIDTH)
    hidden = hn.pack([draw(s) for s in states], WIDTH)
    results = responses(x, hidden, parents, task)
    if task != "common":
        slowed = tuple(sd.slow(v, states, rng) if i in decoys else v for i, v in enumerate(x))
        sd.guard(x, slowed, states, decoys)
        x = slowed
    return x, results


def training(seed):
    # Replay the saved training design. The ts-00031 test fields are discarded.
    previous, parents, decoys = sd.collection(seed)
    fit = {k: (d["inputs"]["slow"], d["results"]) for k, d in previous.items()}
    fit["common"] = block("common", N, parents, decoys, random.Random(f"ts32-fit-{seed}"))
    rng = random.Random(f"ts32-validation-{seed}")
    validation = {k: block(k, VALIDATE, parents, decoys, rng) for k in TASKS}
    return fit, validation, parents


def decision(proposal, history, inputs, target):
    """After fitting once, compare to a fixed majority prediction. No rewiring."""
    constant = int(history.bit_count() > N // 2)
    baseline = ((1 << VALIDATE) - 1) * constant
    errors = hn.predict(proposal, inputs, VALIDATE) ^ target
    baseline_errors = baseline ^ target
    wins = baseline_errors & ~errors
    losses = errors & ~baseline_errors
    gain = wins.bit_count() - losses.bit_count()
    trace = "".join("+" if (wins >> i) & 1 else "-" if (losses >> i) & 1 else "."
                    for i in range(VALIDATE))
    return dict(**proposal, constant=constant, trace=trace, gain=gain, keep=gain >= MARGIN)


def learn(x, y, check_x, check_y):
    models = sd.fit(x, y, "centered")
    return [decision(model, history, check_x, target)
            for model, history, target in zip(models, y, check_y, strict=True)]


def prepare(seed):
    fit, validation, parents = training(seed)
    frozen = {}
    for task in TASKS:
        x, y = fit[task]
        check_x, check_y = validation[task]
        frozen[task] = {src: learn(x, y[src], check_x, check_y[src]) for src in SOURCES}
    return frozen, parents


def fresh(seed):
    rng = random.Random(f"ts32-fair-{seed}")

    def draw():
        return hn.pack([rng.getrandbits(WIDTH) for _ in range(TEST)], WIDTH)

    return draw(), draw()


def evaluate(bank, x, results, wiring):
    evaluated = []
    for i, (proposal, y) in enumerate(zip(bank, results, strict=True)):
        hits = TEST - (hn.predict(proposal, x, TEST) ^ y).bit_count()
        baseline = y.bit_count() if proposal["constant"] else TEST - y.bit_count()
        correct = tuple(proposal["pair"]) == wiring[i] if wiring else None
        evaluated.append(dict(**proposal, exact=correct, hits=hits, baseline=baseline))
    accepted = [row for row in evaluated if row["keep"]]
    accepted_hits = sum(row["hits"] for row in accepted)
    forced = sum(row["hits"] for row in evaluated)
    baseline = sum(row["baseline"] for row in evaluated)
    deployed = accepted_hits + sum(row["baseline"] for row in evaluated if not row["keep"])
    summary = dict(accepted=len(accepted), accepted_hits=accepted_hits, forced=forced,
                   deployed=deployed, constant=baseline, delta=deployed-forced,
                   forced_exact=sum(row["exact"] for row in evaluated) if wiring else None,
                   kept_exact=sum(row["exact"] for row in accepted) if wiring else None)
    return summary, evaluated


def checks(counts):
    checks = {}
    total = CELLS * TEST
    for task, group in counts.items():
        visible, hidden = group["visible"], group["hidden"]
        minimum = 90 if task == "xor" else 95
        checks[task] = dict(
            exact=visible["kept_exact"] >= 28,
            cost=100 * visible["delta"] >= -4 * total,
            accuracy=100 * visible["deployed"] >= minimum * total,
            refusals=hidden["accepted"] <= 4,
            fallback=100 * abs(hidden["deployed"] - hidden["constant"]) <= 2 * total,
        )
    return checks


def experiment():
    # Finish every selection and refusal before drawing a single new test observation.
    frozen = {seed: prepare(seed) for seed in SEEDS}
    runs, evidence = {}, {}
    for seed, (models, parents) in frozen.items():
        x, hidden = fresh(seed)
        counts, details = {}, {}
        for task, groups in models.items():
            y = responses(x, hidden, parents, task)
            counts[task], details[task] = {}, {}
            for src, bank in groups.items():
                wiring = parents if src == "visible" else None
                counts[task][src], details[task][src] = evaluate(bank, x, y[src], wiring)
        runs[str(seed)] = dict(counts=counts, checks=checks(counts))
        evidence[str(seed)] = dict(parents=parents, models=details)
    passed = {k: all(all(run["checks"][k].values()) for run in runs.values()) for k in TASKS}
    summary = dict(train=N, validation=VALIDATE, margin=MARGIN, test=TEST, receivers=CELLS,
                   runs=runs, original=passed["and"] and passed["xor"],
                   challenge=passed["common"], robust=all(passed.values()))
    return summary, evidence


def artifacts(summary, evidence):
    template = Path(__file__).with_name("refuse_links.html.in").read_text(encoding="utf-8")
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
    print("Original", summary["original"], "Challenge", summary["challenge"],
          "Robust", summary["robust"])


if __name__ == "__main__":
    main()
