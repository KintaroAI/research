"""C118. Test a tenfold smaller selector rate after the two-board warmup."""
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
import release_selector as t

RATES = {"Standard": .005, "Small": .0005}
PILOT = {11601: 55, 11602: 49, 11701: 53, 11702: 49}


def train(dest, seed, rate, router, bank, calls):
    """Run one continuous upper optimizer. A frozen selector has no gradient or Adam state."""
    start = time.process_time()
    upper = r.fresh(seed)
    optimizer = torch.optim.Adam([{"params": upper.parameters(), "lr": .005},
                                  {"params": router.parameters(), "lr": RATES[rate]}])
    history = [t.snapshot(upper, router)]
    records, clocks = [], [(0, 0, 0)]
    for step, (i, j) in enumerate(calls):
        if r.SAME[i, j]:
            raise ValueError("withheld request")
        router.requires_grad_(step >= 48)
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
        size = sum(value.numel() for entry in optimizer.state.values() for value in entry.values())
        clocks.append((t.clock(optimizer, upper), t.clock(optimizer, router), size))
        history.append(t.snapshot(upper, router))
    seconds = time.process_time()-start
    history = {k: np.stack([row[k] for row in history]) for k in history[0]}
    np.savez(dest/"Delayed_history.npz", **history)
    np.save(dest/"Delayed_pre.npy", records)
    np.save(dest/"Delayed_clocks.npy", clocks)
    return history, np.array(records), np.array(clocks), seconds


def fixture(dest):
    seed = 11800
    rng = np.random.default_rng(seed)
    bank = dict(labels=rng.integers(2, size=(49, 2, 16, 6), dtype=np.int8),
                values=torch.tensor(rng.uniform(-1, 1, (49, 2, 16, 6))),
                cues=torch.tensor(rng.uniform(-1, 1, (49, 2, 6, 2, 16, 16))))
    dest.mkdir()
    np.savez(dest/"fixture.npz", **bank)
    fits = {}
    for rate in RATES:
        (dest/rate).mkdir()
        fits[rate] = train(dest/rate, seed, rate, c.CueReader(seed).double(), bank, r.schedule(seed)[:49])
    return fits


def first_ratio(fits):
    ref = fits["Standard"][0]
    small = fits["Small"][0]
    movements = [t.movement(x)[1][49] for x in (ref, small)]
    count = np.ones(50, dtype=bool)
    for k, v in ref.items():
        if k.startswith("upper."):
            count &= (v[:50] == small[k][:50]).reshape(50, -1).all(1)
        else:
            np.testing.assert_array_equal(v[:49], small[k][:49])
            np.testing.assert_allclose(small[k][49]-v[48], .1*(v[49]-v[48]), atol=1e-12, rtol=1e-10)
    return float(movements[1]/movements[0]), int(count.sum())


@torch.no_grad()
def read(router, tiles, key):
    """The margin compares the intended address with its strongest competitor per tile."""
    scores = router(tiles)
    symbols = np.array(c.KEY[key-200])[c.ORDERS[::2]]
    ordered = c.pair_scores(scores[:, :, symbols]).argmax(-1)
    raw = scores.numpy()
    wanted = np.argsort(c.KEY[key-200])
    true = raw[..., np.arange(4), wanted]
    rivals = np.where(np.eye(4, dtype=bool)[wanted], -np.inf, raw).max(-1)
    return raw.argmax(-1), ordered.numpy(), (true-rivals).min()


def setup(args, spec):
    base = argparse.Namespace(**vars(args))
    base.out = args.out/"upstream"
    base.out.mkdir()
    r.setup(base, spec)
    evidence = json.loads((base.out/"evidence.json").read_text())

    def record(metric, group, value, count):
        evidence["observations"].append(dict(metric=metric, group=group, value=float(value), count=count))

    fits = fixture(args.out/"fixture")
    for rate, (history, _, clocks, _) in fits.items():
        changed, distance = t.movement(history)
        record("constant selector through 48", rate, (~changed[:48]).sum(), 48)
        record("upper optimizer counter", rate, clocks[-1, 0], 49)
        record("selector optimizer counter", rate, clocks[-1, 1], 49)
        record("first movement", rate, distance[49], 474)
    ratio, count = first_ratio(fits)
    record("absolute ratio error", "fixture", abs(ratio-.1), 474)
    record("matching upper states", "fixture", count, 50)
    for seed, first in PILOT.items():
        key = t.origin(seed)
        directory = args.out/f"pilot_{seed}"
        directory.mkdir()
        fields = r.make_source(seed, 24, 1)
        r.save_source(directory, "held", fields)
        tiles = torch.tensor(np.stack([c.render(source)[1] for source in fields], 1)).double()
        router = r.selector(args, key, t.KIND, 512)
        with np.load(args.reference/str(seed)/"Delayed_history.npz") as saved:
            history = dict(saved)
        _, distance = t.movement(history)
        record("first movement", str(seed), distance[49], 474)
        for step in (48, first):
            r.restore(router, {k: v[step] for k, v in history.items()}, "router")
            addresses, orders, margin = read(router, tiles, key)
            np.savez(directory/f"{step}.npz", addresses=addresses, routes=orders, margin=margin)
            for i, side in enumerate("AB"):
                name = f"{seed} {step} {side}"
                record("addresses", name, (addresses[:, i] == np.argsort(c.KEY[key-200])).sum(), 96)
                record("ordered requests", name, (orders[:, i] == np.arange(0, 12, 2)).sum(), 144)
            print("C117", seed, "step", step, "minimum margin", margin)
    p.save_json(args.out/"evidence.json", evidence)


def trace(args, dest, key, bank, history):
    router = r.selector(args, key, t.KIND, 512)
    rows = []
    for step in range(241):
        r.restore(router, {k: v[step] for k, v in history.items()}, "router")
        rows.append(read(router, bank["tiles"], key))
    addresses, routes, margins = map(np.stack, zip(*rows))
    np.savez(dest/"Delayed_routes.npz", addresses=addresses, routes=routes, margin=margins)
    return addresses, routes, margins


def match_archive(args, seed, history, pre, clocks, addresses, routes, stats):
    prior = args.reference/str(seed)
    for suffix, observed in (("pre", pre), ("clocks", clocks)):
        np.testing.assert_array_equal(observed, np.load(prior/f"Delayed_{suffix}.npy"))
    with np.load(prior/"Delayed_history.npz") as stored:
        if set(stored) != set(history):
            raise ValueError("different parameter set")
        for name, v in history.items():
            np.testing.assert_array_equal(v, stored[name])
    with np.load(prior/"Delayed_routes.npz") as archive:
        np.testing.assert_array_equal(addresses, archive["addresses"])
        np.testing.assert_array_equal(routes, archive["routes"])
    old = json.loads((args.reference/"summary.json").read_text())["results"][str(seed)]["Delayed"]
    if any(v != old["steps"][str(k)] for k, v in stats.items()):
        raise ValueError("unmatched C117 task scores")


def materialize(args, spec, seed):
    location = args.out/str(seed)
    location.mkdir()
    key = t.origin(seed)
    model = r.frozen(args, spec, key, t.KIND)
    calls = r.schedule(seed)
    np.save(location/"schedule.npy", calls)
    banks = []
    for split, size, odd in (("train", 240, False), ("held", 24, True)):
        fields = r.make_source(seed, size, odd, train=not odd)
        r.save_source(location, split, fields)
        bank = r.prepare(model, fields, key, t.KIND)
        r.save_bank(location, split, bank)
        with np.load(args.reference/str(seed)/f"{split}_bank.npz") as saved:
            for k, v in saved.items():
                np.testing.assert_array_equal(v, bank[k])
        banks.append(bank)
    r.same(model, args.base/f"{key-300}_{t.KIND}_final.npz")
    return calls, *banks


def check_pair(dest, fit):
    ref = dest.parent/"Standard"
    with np.load(ref/"Delayed_history.npz") as old:
        ratio, matched = first_ratio({"Standard": (dict(old),), "Small": fit})
    for suffix, observed, count in (("pre", fit[1], 49), ("clocks", fit[2], 50)):
        np.testing.assert_array_equal(np.load(ref/f"Delayed_{suffix}.npy")[:count], observed[:count])
    if matched != 50 or abs(ratio-.1) > 1e-10:
        raise ValueError("first step was not scaled as intended")
    return ratio


def execute(args, seed, rate, calls, training, held):
    key = t.origin(seed)
    dest = args.out/str(seed)/rate
    dest.mkdir()
    router = r.selector(args, key, t.KIND, 512)
    fit = train(dest, seed, rate, router, training, calls)
    history, pre, clocks, seconds = fit
    ratio = check_pair(dest, fit) if rate == "Small" else None
    checkpoints = {i: {k: v[i] for k, v in history.items()} for i in t.CHECKPOINTS}
    steps = r.evaluate(args, dest, key, t.KIND, "Delayed", held, checkpoints)
    addresses, routes, margin = trace(args, dest, key, held, history)
    if rate == "Standard":
        match_archive(args, seed, history, pre, clocks, addresses, routes, steps)
    summary = t.describe(key, history, pre, clocks, addresses, routes, steps)
    summary["timeline"]["margin"] = margin.tolist()
    print(seed, rate, "loss steps", summary["lost_after_release"], "minimum margin", margin[49:].min(),
          "changed", summary["changed_updates"], "passes", summary["retained"])
    return dict(steps=steps, fit_cpu=seconds, first_ratio=ratio, **summary)


def run(args, spec):
    cpu, wall = time.process_time(), time.monotonic()
    rows = {seed: {} for seed in t.SEEDS}
    banks = {}
    for seed in t.SEEDS:
        banks[seed] = materialize(args, spec, seed)
        rows[seed]["Standard"] = execute(args, seed, "Standard", *banks[seed])
        if not rows[seed]["Standard"]["lost_after_release"]:
            raise ValueError("no interruption reproduced")
    p.save_json(args.out/"standard.json", rows)
    print("C117 reproduced in full")
    for seed in t.SEEDS:
        rows[seed]["Small"] = execute(args, seed, "Small", *banks[seed])
    passes = all(row["Small"]["retained"] for row in rows.values())
    p.save_json(args.out/"summary.json", dict(results=rows, passes=passes, cpu_seconds=time.process_time()-cpu,
                                              wall_seconds=time.monotonic()-wall))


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
            raise ValueError("C117 reference changed")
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
