"""C117. Vary the selector's first Adam update on the C116 task."""
import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import torch

import cue_endpoints as c
import patch_logic as p
import recursive_reuse as r

FIRST = {"Frozen": None, "Immediate": 1, "Delayed": 49}
MATCH = {"Frozen": "Reuse", "Immediate": "Continue"}
SEEDS = (11601, 11602, 11701, 11702)
CHECKPOINTS = (0, 24, 48, 49, 52, 72, 120, 192, 240)
KIND = "Contrast"


def origin(seed):
    return seed if seed < 11700 else seed-100


def clock(optimizer, model):
    """One counter per parameter tensor. Lazy initialization counts as zero."""
    steps = {int(optimizer.state.get(v, {}).get("step", 0)) for v in model.parameters()}
    if len(steps) != 1:
        raise ValueError("optimizer step counters disagree")
    return steps.pop()


def snapshot(upper, router):
    return {name+"."+k: v for name, model in (("upper", upper), ("router", router))
            for k, v in p.weights(model).items()}


def train(dest, seed, arm, router, bank, calls):
    """Run one continuous upper optimizer. A frozen selector has no gradient or Adam state."""
    start = time.process_time()
    upper = r.fresh(seed)
    optimizer = torch.optim.Adam([*upper.parameters(), *router.parameters()], lr=.005)
    history = [snapshot(upper, router)]
    records, clocks = [], [(0, 0, 0)]
    for step, (i, j) in enumerate(calls):
        if r.SAME[i, j]:
            raise ValueError("withheld request")
        router.requires_grad_(FIRST[arm] is not None and step+1 >= FIRST[arm])
        cues = bank["cues"][step, [0, 1], [i, j]]
        bits = bank["labels"][step]
        y = torch.tensor((1+bits[0, :, i, None]-bits[1, None, :, j]).reshape(256), dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        scores = r.route_logits(router, cues, False)
        logits = r.upper_logits(upper, bank["values"][step:step+1])
        loss = torch.nn.functional.nll_loss(r.mixture(scores, logits).reshape(256, 3), y)
        with torch.no_grad():
            a, b = scores.argmax(-1)
            pred = logits[0, :, a//2, b//2].argmax(-1)
            records.append((step, i, j, int(a), int(b), int((pred == y).sum()), loss.item()))
        loss.backward()
        optimizer.step()
        size = sum(t.numel() for entry in optimizer.state.values() for t in entry.values())
        clocks.append((clock(optimizer, upper), clock(optimizer, router), size))
        history.append(snapshot(upper, router))
    seconds = time.process_time()-start
    history = {k: np.stack([row[k] for row in history]) for k in history[0]}
    np.savez(dest/f"{arm}_history.npz", **history)
    np.save(dest/f"{arm}_pre.npy", records)
    np.save(dest/f"{arm}_clocks.npy", clocks)
    return history, np.array(records), np.array(clocks), seconds


def movement(history):
    packed = np.concatenate([v.reshape(len(v), -1) for k, v in history.items() if k.startswith("router.")], 1)
    return (np.diff(packed, axis=0) != 0).any(1), np.linalg.norm(packed-packed[0], axis=1)


def matched(args, seed, arm, history, records):
    path = args.reference/str(seed)/KIND
    n = len(records)
    with np.load(path/f"{MATCH[arm]}_history.npz") as known:
        if set(known) != set(history):
            raise ValueError("different weight set")
        weights = np.stack([(known[k][:n+1] == v).reshape(n+1, -1).all(1) for k, v in history.items()])
    before = np.load(path/f"{MATCH[arm]}_pre.npy")[:n]
    return int(weights.all(0).sum()), int((before == records).all(1).sum())


def fixture(dest):
    """Boundary test with independent synthetic signals and random initial cells."""
    dest.mkdir()
    seed = 11700
    rng = np.random.default_rng(seed)
    bank = dict(labels=rng.integers(2, size=(49, 2, 16, 6), dtype=np.int8),
                values=torch.tensor(rng.uniform(-1, 1, (49, 2, 16, 6))),
                cues=torch.tensor(rng.uniform(-1, 1, (49, 2, 6, 2, 16, 16))))
    np.savez(dest/"fixture.npz", **bank)
    for arm in FIRST:
        router = c.CueReader(seed).double()
        history, _, clocks, _ = train(dest, seed, arm, router, bank, r.schedule(seed)[:49])
        yield arm, clocks[-1], int(movement(history)[0].sum())


def setup(args, spec):
    upstream = args.out/"upstream"
    upstream.mkdir()
    base = argparse.Namespace(**vars(args))
    base.out = upstream
    r.setup(base, spec)
    evidence = json.loads((upstream/"evidence.json").read_text())

    def record(metric, group, value, count):
        evidence["observations"].append(dict(metric=metric, group=group, value=int(value), count=count))

    for arm, last, changed in fixture(args.out/"fixture"):
        record("upper optimizer count", arm, last[0], 49)
        record("selector optimizer count", arm, last[1], 49)
        record("selector updates changing weights", arm, changed, 49)
    for seed in SEEDS[:2]:
        name = f"Continue {seed}"
        dest = args.out/f"pilot_{seed}"
        dest.mkdir()
        lower = r.frozen(args, spec, seed, KIND)
        # C116 sampled all 240 positions before generating its first background.
        train_source = [{k: v[:24] for k, v in b.items()} for b in r.make_source(seed, 240, 0, True)]
        bank = r.prepare(lower, train_source, seed, KIND)
        r.save_bank(dest, "train", bank)
        history, records, _, _ = train(dest, seed, "Immediate", r.selector(args, seed, KIND, 512),
                                        bank, r.schedule(seed)[:24])
        matches, before = matched(args, seed, "Immediate", history, records)
        record("matching weight snapshots", name, matches, 25)
        record("matching pre-update records", name, before, 24)
        held = r.make_source(seed, 24, 1)
        r.save_source(dest, "held", held)
        test = r.prepare(lower, held, seed, KIND)
        r.save_bank(dest, "held", test)
        state = {k: v[-1] for k, v in history.items()}
        row = r.evaluate(args, dest, seed, KIND, "Immediate", test, {24: state})[24]
        record("individual addresses", name, sum(row["addresses"]), 192)
        record("ordered routes", name, sum(row["ordered"]), 288)
        if seed == 11601:
            with np.load(dest/"Immediate_24.npz") as pred:
                record("bottom pair choices", name, (pred["routes"]//2 == 1).sum(), 288)
                record("equal answers", name, (pred["answers"] == 1).sum(), 221184)
        print(name, matches, before, row["addresses"], row["ordered"])
    p.save_json(args.out/"evidence.json", evidence)


@torch.no_grad()
def route_history(args, dest, seed, arm, bank, history):
    """Score each symbol once on each saved selector. Check against full paired reads."""
    key = origin(seed)
    router = r.selector(args, key, KIND, 512)
    tiles = np.array(c.KEY[key-200])[c.ORDERS[::2]]
    destinations, routes = [], []
    for step in range(241):
        state = {k: v[step] for k, v in history.items()}
        r.restore(router, state, "router")
        raw = router(bank["tiles"])
        destinations.append(raw.argmax(-1).numpy())
        routes.append(c.pair_scores(raw[:, :, tiles]).argmax(-1).numpy())
    addresses, choices = np.array(destinations), np.array(routes)
    np.savez(dest/f"{arm}_routes.npz", addresses=addresses, routes=choices)
    return addresses, choices


def describe(key, history, records, clocks, addresses, routes, steps):
    changed, distance = movement(history)
    hits = (addresses == np.argsort(c.KEY[key-200])).sum((1, 3))
    ordered = (routes == np.arange(6)*2).sum((1, 3))
    unordered = (routes//2 == np.arange(6)).sum((1, 3))
    pairs = np.array([len(np.unique(row//2)) for row in routes])
    lost = (hits.min(1) < 96*.99) | (ordered.min(1) < 144*.99)
    for k, row in steps.items():
        if row["addresses"] != hits[k].tolist() or row["ordered"] != ordered[k].tolist():
            raise ValueError("tile caching changed staged address scores")

    def first(mask):
        return int(np.argmax(mask)) if mask.any() else None

    return dict(first_loss=first(lost), first_collapse=first(pairs == 1),
                min_addresses=hits.min(0).tolist(), min_ordered=ordered.min(0).tolist(),
                lost_after_release=int(lost[49:].sum()), upper_updates=int(clocks[-1, 0]),
                selector_updates=int(clocks[-1, 1]), changed_updates=int(changed.sum()),
                max_displacement=float(distance.max()), displacement=float(distance[-1]),
                optimizer_scalars=int(clocks[-1, 2]), pre_errors=int(61440-records[:, 5].sum()),
                final_loss=bool(lost[-1]), retained=bool(steps[240]["passes"] and not lost[49:].any()
                                                        and changed[48:].any()),
                timeline=dict(addresses=hits.tolist(), ordered=ordered.tolist(), unordered=unordered.tolist(),
                              distinct=pairs.tolist(), displacement=distance.tolist()))


def decisions(rows):
    output = {}
    for group, seeds in (("known", SEEDS[:2]), ("fresh", SEEDS[2:])):
        frozen = [rows[s]["Frozen"]["steps"][240]["passes"] for s in seeds]
        failures = [rows[s]["Immediate"]["final_loss"] for s in seeds]
        delayed = [rows[s]["Delayed"]["retained"] for s in seeds]
        output[group] = dict(frozen=frozen, immediate_loss=failures, delayed=delayed,
                             rescue=bool(all(frozen) and all(delayed) and
                                         (failures[0] if group == "known" else any(failures))))
    return output


def main_seed(args, spec, reference, seed):
    key = origin(seed)
    dest = args.out/str(seed)
    dest.mkdir()
    model = r.frozen(args, spec, key, KIND)
    source = r.make_source(seed, 240, 0, True)
    r.save_source(dest, "train", source)
    bank = r.prepare(model, source, key, KIND)
    r.save_bank(dest, "train", bank)
    calls = r.schedule(seed)
    np.save(dest/"schedule.npy", calls)
    fits = {}
    for arm in FIRST:
        fits[arm] = train(dest, seed, arm, r.selector(args, key, KIND, 512), bank, calls)
        history, pre, clocks, _ = fits[arm]
        if seed == key and arm in MATCH and matched(args, seed, arm, history, pre) != (241, 240):
            raise ValueError(f"mismatch with C116 training {seed} {arm}")
        if arm == "Delayed":
            fixed = fits["Frozen"]
            for name, trajectory in history.items():
                np.testing.assert_array_equal(trajectory[:49], fixed[0][name][:49])
            np.testing.assert_array_equal(pre[:48], fixed[1][:48])
            np.testing.assert_array_equal(clocks[:49], fixed[2][:49])
    held = r.make_source(seed, 24, 1)
    r.save_source(dest, "held", held)
    test = r.prepare(model, held, key, KIND)
    r.save_bank(dest, "held", test)
    scores = {}
    for arm, (history, pre, clocks, seconds) in fits.items():
        checkpoints = {step: {k: v[step] for k, v in history.items()} for step in CHECKPOINTS}
        steps = r.evaluate(args, dest, key, KIND, arm, test, checkpoints)
        if seed == key and arm in MATCH:
            prior = reference["results"][f"{key}_{KIND}"]["arms"][MATCH[arm]]["steps"]
            if any(prior[str(step)] != steps[step] for step in r.STEPS):
                raise ValueError(f"mismatch with C116 held {seed} {arm}")
        addresses, routes = route_history(args, dest, seed, arm, test, history)
        record = describe(key, history, pre, clocks, addresses, routes, steps)
        scores[arm] = dict(steps=steps, **record, fit_cpu=seconds)
        print(seed, arm, {k: v for k, v in record.items() if k != "timeline"})
    r.same(model, args.base/f"{key-300}_{KIND}_final.npz")
    return scores


def run(args, spec):
    cpu, wall = time.process_time(), time.monotonic()
    reference = json.loads((args.reference/"summary.json").read_text())
    rows = {}
    for seed in SEEDS:
        rows[seed] = main_seed(args, spec, reference, seed)
        if seed == 11602:
            p.save_json(args.out/"known.json", rows)
            print("C116 training and test scores reproduced")
    result = decisions(rows)
    p.save_json(args.out/"summary.json", dict(results=rows, decisions=result, cpu_seconds=time.process_time()-cpu,
                                              wall_seconds=time.monotonic()-wall))
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("setup", "run"))
    for key in ("base", "spec", "selectors", "reference", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    signal.alarm(1200)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec = json.loads(args.spec.read_text())
    r.validate(args, spec)
    for name, expected in spec["reference"].items():
        if c.digest(args.reference/name) != expected:
            raise ValueError("C116 reference changed")
    info = dict(command=[sys.executable, *sys.argv], python=sys.version, torch=torch.__version__,
                numpy=np.__version__, device="cpu", threads=torch.get_num_threads(),
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                code_sha256=c.digest(__file__), spec_sha256=c.digest(args.spec))
    if args.stage == "setup":
        args.out.mkdir(exist_ok=False, parents=True)
    else:
        before = json.loads((args.out/"setup.json").read_text())
        if any(info[k] != before[k] for k in info if k not in ("command", "revision")):
            raise RuntimeError("configuration changed")
        if not (args.out/"setup_verified.json").is_file():
            raise RuntimeError("verify setup first")
    with (args.out/(args.stage+".json")).open("x") as handle:
        json.dump(info, handle, indent=2)
    if args.stage == "setup":
        setup(args, spec)
    else:
        run(args, spec)
