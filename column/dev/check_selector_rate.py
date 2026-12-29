"""C118. Rebuild route margins, held outputs, optimizer clocks and paired histories in NumPy."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

import check_cue_endpoints as cues
import check_recursive_reuse as q
import check_release_selector as earlier
from check_patch_logic import require, load

RATES = ("Standard", "Small")
FIRST_LOSS = {11601: 55, 11602: 49, 11701: 53, 11702: 49}
equal = np.testing.assert_array_equal


def paired(standard, small):
    """Ratio on the first active update. Verify all 474 increments individually too."""
    require(set(standard) == set(small), "weight names")
    left, right = [], []
    for k, old in standard.items():
        new = small[k]
        if k.startswith("upper."):
            equal(old[:50], new[:50])
        else:
            equal(old[:49], new[:49])
            left.extend((old[49]-old[48]).ravel())
            right.extend((new[49]-new[48]).ravel())
    require(len(left) == 474, "selector size")
    q.close(np.array(left)/10, np.array(right))
    ratio = np.sqrt(np.dot(right, right)/np.dot(left, left))
    require(abs(ratio-.1) < 1e-10, "first movement ratio")
    return ratio


def inspect(key, tiles, weights):
    """Recover signed gaps in corner order without consulting the runner's margin code."""
    guessed, chosen, gaps = [], [], []
    for images in tiles:
        paired_scores, right = cues.route(key-200, weights, images)
        # In the first four requests, the first tile names corners 0, 1, 2, 3.
        by_corner = paired_scores[:, :4, 0]
        for corner in range(4):
            desired = by_corner[:, corner, corner]
            rivals = np.delete(by_corner[:, corner], corner, axis=-1)
            gaps.append(np.min(desired[:, None]-rivals))
        addresses = by_corner[:, cues.DESTINATION[key-200]].argmax(-1)
        equal(addresses == cues.DESTINATION[key-200], right)
        guessed.append(addresses)
        chosen.append(cues.choices(paired_scores[:, ::2]))
    return np.stack(guessed, 1), np.stack(chosen, 1), min(gaps)


def setup(args, spec):
    clone = argparse.Namespace(**vars(args))
    clone.out = args.out/"upstream"
    upstream = q.setup(clone, spec)
    base = json.loads((clone.out/"evidence.json").read_text())["observations"]
    record = json.loads((args.out/"evidence.json").read_text())
    require(record["spec_sha256"] == q.digest(args.spec), "spec hash")
    rows = record["observations"]
    require(rows[:len(base)] == base, "upstream evidence changed")
    extra = {(r["metric"], r["group"]): (r["value"], r["count"]) for r in rows[len(base):]}
    require(len(rows) == len(base)+len(extra), "duplicate gate")

    def verify(metric, group, value, count):
        actual, n = extra.pop((metric, group))
        q.close(actual, value)
        require(n == count, "denominator")

    fixture = []
    for label in RATES:
        dest = args.out/"fixture"/label
        history = load(dest/"Delayed_history.npz")
        fixture.append(history)
        clock, altered, delta = earlier.verify_clock(dest, "Delayed", history)
        verify("constant selector through 48", label, (~altered[:48]).sum(), 48)
        verify("upper optimizer counter", label, clock[-1, 0], 49)
        verify("selector optimizer counter", label, clock[-1, 1], 49)
        verify("first movement", label, delta[49], 474)
    ratio = paired(*fixture)
    verify("absolute ratio error", "fixture", abs(ratio-.1), 474)
    verify("matching upper states", "fixture", 50, 50)
    for seed, key in earlier.ORIGINS.items():
        dest = args.out/f"pilot_{seed}"
        held = q.independent_data(dest, "held", seed, 1, 24)
        ref = args.reference/str(seed)
        history = load(ref/"Delayed_history.npz")
        raw = load(ref/"Delayed_routes.npz")
        distance = np.sqrt(sum(np.square(v[49]-v[48]).sum() for k, v in history.items()
                               if k.startswith("router.")))
        verify("first movement", str(seed), distance, 474)
        for step in (48, FIRST_LOSS[seed]):
            router = q.weights(history, step)[1]
            addresses, routes, margin = inspect(key, [board[3] for board in held], router)
            saved = load(dest/f"{step}.npz")
            equal(raw["addresses"][step], addresses)
            equal(raw["routes"][step], routes)
            equal(saved["addresses"], addresses)
            equal(saved["routes"], routes)
            q.close(saved["margin"], margin)
            for i, side in enumerate("AB"):
                name = f"{seed} {step} {side}"
                verify("addresses", name, (addresses[:, i] == cues.DESTINATION[key-200]).sum(), 96)
                verify("ordered requests", name, (routes[:, i] == np.arange(0, 12, 2)).sum(), 144)
            print(name, "verified")
    require(not extra, "extra observations")
    return dict(observations=len(rows), upstream=upstream, paired_ratio=ratio)


def check_trajectory(dest, key, tiles, history, detail):
    trace = load(dest/"Delayed_routes.npz")
    report = detail["timeline"]
    losses, collapses = [], []
    addresses, routes = [], []
    for i in range(241):
        symbols, choices, gap = inspect(key, tiles, q.weights(history, i)[1])
        equal(trace["addresses"][i], symbols)
        equal(trace["routes"][i], choices)
        q.close(trace["margin"][i], gap)
        q.close(report["margin"][i], gap)
        address = (symbols == cues.DESTINATION[key-200]).sum((0, 2))
        ordered = (choices == np.arange(0, 12, 2)).sum((0, 2))
        unordered = (choices//2 == np.arange(6)).sum((0, 2))
        addresses.append(address)
        routes.append(ordered)
        equal(report["addresses"][i], address)
        equal(report["ordered"][i], ordered)
        equal(report["unordered"][i], unordered)
        count = len(set((choices//2).ravel()))
        require(report["distinct"][i] == count, "pair count")
        if count == 1:
            collapses.append(i)
        if address.min()/96 < .99 or ordered.min()/144 < .99:
            losses.append(i)
    equal(np.min(addresses, 0), detail["min_addresses"])
    equal(np.min(routes, 0), detail["min_ordered"])
    require(detail["first_collapse"] == next(iter(collapses), None), "collapse")
    require(detail["first_loss"] == next(iter(losses), None), "first loss")
    require(detail["final_loss"] == (240 in losses), "final loss")
    late = sum(i > 48 for i in losses)
    require(detail["lost_after_release"] == late, "loss count")
    return trace, late


def standard_match(args, dest, seed, history, pre, clocks, trace, steps):
    base = args.reference/str(seed)
    prior = load(base/"Delayed_history.npz")
    require(set(prior) == set(history), "reference names")
    for k, v in history.items():
        equal(prior[k], v)
    equal(pre, np.load(base/"Delayed_pre.npy"))
    equal(clocks, np.load(base/"Delayed_clocks.npy"))
    for k, x in load(base/"Delayed_routes.npz").items():
        equal(x, trace[k])
    old = json.loads((args.reference/"summary.json").read_text())["results"][str(seed)]["Delayed"]
    require(old["steps"] == steps, "C117 summaries")
    require(old["first_loss"] == FIRST_LOSS[seed], "unexpected failure time")


def verify_fit(args, spec, dest, seed, key, rate, train, held, calls, stats):
    history = load(dest/"Delayed_history.npz")
    original = q.selector(args, spec, key, "Contrast", 512)
    start = q.weights(history, 0)[1]
    for k, v in original.items():
        equal(v, start[k])
    times, changed, distance = earlier.verify_clock(dest, "Delayed", history)
    equal([stats["upper_updates"], stats["selector_updates"], stats["optimizer_scalars"]], times[-1])
    require(stats["changed_updates"] == changed.sum(), "movement count")
    q.close(stats["timeline"]["displacement"], distance)
    q.close(stats["displacement"], distance[-1])
    q.close(stats["max_displacement"], max(distance))
    pre = np.load(dest/"Delayed_pre.npy")
    correct = q.prequential(train, calls, history, key, pre, False)
    require(stats["pre_errors"] == 61440-correct, "practice errors")
    trace, late = check_trajectory(dest, key, [board[4] for board in held], history, stats)
    if rate == "Standard":
        require(late > 0, "no failure")
        standard_match(args, dest, seed, history, pre, times, trace, stats["steps"])
    else:
        baseline = dest.parent/"Standard"
        ratio = paired(load(baseline/"Delayed_history.npz"), history)
        q.close(ratio, stats["first_ratio"])
        equal(pre[:49], np.load(baseline/"Delayed_pre.npy")[:49])
    wrong = 0
    for step in earlier.STEPS:
        saved = load(dest/f"Delayed_{step}.npz")
        equal(saved["addresses"], trace["addresses"][step])
        equal(saved["routes"], trace["routes"][step])
        report, missing, _, _, _ = q.examine(saved, key, held, *q.weights(history, step), False)
        wrong += missing
        require(report == stats["steps"][str(step)], f"decision totals {seed} {rate} {step}")
    keep = bool(changed[48:].any() and not late and report["passes"])
    require(stats["retained"] == keep, "retention flag")
    return wrong, keep


def run(args, spec):
    report = json.loads((args.out/"summary.json").read_text())
    previous = json.loads((args.out/"standard.json").read_text())
    wrong = 0
    kept = []
    for seed, key in earlier.ORIGINS.items():
        folder = args.out/str(seed)
        rows = report["results"][str(seed)]
        require(previous[str(seed)] == {"Standard": rows["Standard"]}, "reference boundary")
        calls = q.schedule(folder, seed)
        training = q.independent_data(folder, "train", seed, 0, 240, True)
        boards = q.independent_data(folder, "held", seed, 1, 24)
        train = q.read_lower(args, spec, training, folder, "train", key, "Contrast")
        held = q.read_lower(args, spec, boards, folder, "held", key, "Contrast")
        for name in ("train_bank.npz", "held_bank.npz"):
            for k, target in load(args.reference/str(seed)/name).items():
                equal(load(folder/name)[k], target)
        for rate in RATES:
            count, passed = verify_fit(args, spec, folder/rate, seed, key, rate, train, held, calls, rows[rate])
            wrong += count
            if rate == "Small":
                kept.append(passed)
            print(seed, rate, "verified")
    require(report["passes"] == all(kept), "joint decision")
    return dict(addresses=8*241*192, routes=8*241*288, preupdate_records=8*240,
                held_answers=8*len(earlier.STEPS)*221184, swapped_answers=8*len(earlier.STEPS)*221184,
                missing_marker_checks=wrong)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("setup", "run"))
    for key in ("base", "spec", "selectors", "reference", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    source = json.loads((args.out/f"{args.stage}.json").read_text())
    require(source["code_sha256"] == q.digest(Path(__file__).with_name("selector_rate.py")), "runner")
    require(source["spec_sha256"] == q.digest(args.spec), "specification")
    for name, wanted in spec["reference"].items():
        require(q.digest(args.reference/name) == wanted, "reference hash")
    start = time.process_time()
    report = setup(args, spec) if args.stage == "setup" else run(args, spec)
    report.update(cpu_seconds=time.process_time()-start, verifier=q.digest(Path(__file__)))
    print(report)
    target = args.out/f"{args.stage}_verified.json"
    if target.exists():
        old = json.loads(target.read_text())
        for k in report.keys()-{"cpu_seconds"}:
            require(old[k] == report[k], "audit changed")
    else:
        target.write_text(json.dumps(report, indent=2)+"\n")
