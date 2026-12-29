"""C117 independent reconstruction, using the C116 NumPy checker and no training imports."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

import check_recursive_reuse as q
from check_patch_logic import require, load
from check_cue_endpoints import DESTINATION

STEPS = [0, 24, 48, 49, 52, 72, 120, 192, 240]
ORIGINS = {11601: 11601, 11602: 11602, 11701: 11601, 11702: 11602}
ARMS = ["Frozen", "Immediate", "Delayed"]
PRIOR = {"Frozen": "Reuse", "Immediate": "Continue"}
equal = np.testing.assert_array_equal


def verify_clock(dest, arm, history):
    counter = np.load(dest/f"{arm}_clocks.npy")
    index = np.arange(len(counter))
    expected = {"Frozen": index*0, "Immediate": index, "Delayed": np.maximum(index-48, 0)}[arm]
    equal(counter[:, 0], index)
    equal(counter[:, 1], expected)
    equal(counter[:, 2], (index > 0)*953 + (expected > 0)*967)
    altered = np.zeros(len(index)-1, dtype=bool)
    square = np.zeros(len(index))
    for k, v in history.items():
        require(len(v) == len(index) and np.isfinite(v).all(), "parameter sequence")
        if k.startswith("router."):
            axes = tuple(range(1, v.ndim))
            altered |= (v[:-1] != v[1:]).any(axes)
            square += ((v-v[0])**2).sum(axes)
    require(not altered[np.diff(expected) == 0].any(), "selector changed while frozen")
    return counter, altered, np.sqrt(square)


def frozen_prefix(dest, delayed):
    frozen = load(dest/"Frozen_history.npz")
    require(frozen.keys() == delayed.keys(), "parameter names")
    for key in frozen:
        equal(frozen[key][:49], delayed[key][:49])
    equal(np.load(dest/"Frozen_pre.npy")[:48], np.load(dest/"Delayed_pre.npy")[:48])


def reproduce(args, seed, history, archive, arm):
    ref = args.reference/str(seed)/"Contrast"
    weights = load(ref/f"{PRIOR[arm]}_history.npz")
    require(history.keys() == weights.keys(), "parameter names differ")
    for k in weights:
        equal(history[k], weights[k][:len(archive)+1])
    equal(archive, np.load(ref/f"{PRIOR[arm]}_pre.npy")[:len(archive)])


def setup(args, spec):
    upstream = argparse.Namespace(**vars(args))
    upstream.out = args.out/"upstream"
    audit = q.setup(upstream, spec)
    base = json.loads((upstream.out/"evidence.json").read_text())["observations"]
    report = json.loads((args.out/"evidence.json").read_text())
    require(report["spec_sha256"] == q.digest(args.spec), "spec")
    rows = report["observations"]
    require(rows[:len(base)] == base, "setup rows changed")
    extra = {(x["metric"], x["group"]): (x["value"], x["count"]) for x in rows[len(base):]}
    require(len(rows) == len(base)+len(extra), "duplicates")

    def verify(metric, group, value, count):
        require(extra.pop((metric, group)) == (value, count), metric+" "+group)

    dest = args.out/"fixture"
    for arm in ARMS:
        history = load(dest/f"{arm}_history.npz")
        times, changed, _ = verify_clock(dest, arm, history)
        if arm == "Delayed":
            frozen_prefix(dest, history)
        verify("upper optimizer count", arm, 49, 49)
        verify("selector optimizer count", arm, times[-1, 1], 49)
        verify("selector updates changing weights", arm, changed.sum(), 49)
    for seed in (11601, 11602):
        dest = args.out/f"pilot_{seed}"
        history = load(dest/"Immediate_history.npz")
        archive = np.load(dest/"Immediate_pre.npy")
        verify_clock(dest, "Immediate", history)
        reproduce(args, seed, history, archive, "Immediate")
        scene = q.independent_data(dest, "held", seed, 1, 24)
        test = q.read_lower(args, spec, scene, dest, "held", seed, "Contrast")
        weights = q.weights(history, 24)
        saved = load(dest/"Immediate_24.npz")
        result, wrong, _, paths, _ = q.examine(saved, seed, test, *weights, False)
        group = f"Continue {seed}"
        verify("matching weight snapshots", group, 25, 25)
        verify("matching pre-update records", group, 24, 24)
        verify("individual addresses", group, sum(result["addresses"]), 192)
        verify("ordered routes", group, sum(result["ordered"]), 288)
        if seed == 11601:
            verify("bottom pair choices", group, (np.stack(paths)//2 == 1).sum(), 288)
            verify("equal answers", group, (saved["answers"] == 1).sum(), 221184)
        print(group, "verified", wrong, "wrong requests")
    require(not extra, "unrecognized gate")
    return dict(upstream=audit, observations=len(rows), pilot_answers=442368)


def verify_routes(dest, arm, key, test, history):
    routes = load(dest/f"{arm}_routes.npz")
    address, ordered, unordered, different, losses = [], [], [], [], []
    for i in range(241):
        _, router = q.weights(history, i)
        symbols, correct, available = [], [], []
        for side in range(2):
            location, evidence = q.route(key, router, test[side][4], False)
            equal(routes["addresses"][i, :, side], location)
            pair = evidence.argmax(-1)
            equal(routes["routes"][i, :, side], pair)
            symbols.append(int((location == DESTINATION[key-200]).sum()))
            correct.append(int((pair == np.arange(0, 12, 2)).sum()))
            available.append(int((pair//2 == np.arange(6)).sum()))
        distinct = len(set((routes["routes"][i]//2).ravel()))
        address.append(symbols)
        ordered.append(correct)
        unordered.append(available)
        different.append(distinct)
        if min(symbols)*100 < 99*96 or min(correct)*100 < 99*144:
            losses.append(i)
    return dict(addresses=address, ordered=ordered, unordered=unordered, distinct=different), losses, routes


def audit_arm(args, dest, reference, seed, key, arm, train, test, calls, record):
    history = load(dest/f"{arm}_history.npz")
    clock, changed, distance = verify_clock(dest, arm, history)
    if arm == "Delayed":
        frozen_prefix(dest, history)
    upper0, router0 = q.weights(history, 0)
    saved = q.selector(args, json.loads(args.spec.read_text()), key, "Contrast", 512)
    require(router0.keys() == saved.keys(), "router buffers")
    for k, v in router0.items():
        equal(v, saved[k])
    start = q.weights(load(dest/"Frozen_history.npz"), 0)[0]
    require(upper0.keys() == start.keys(), "upper parameters")
    for k, v in upper0.items():
        equal(v, start[k])
    pre = np.load(dest/f"{arm}_pre.npy")
    if seed == key and arm in PRIOR:
        reproduce(args, seed, history, pre, arm)
    count = q.prequential(train, calls, history, key, pre, False)
    timeline, losses, routes = verify_routes(dest, arm, key, test, history)
    for k, v in timeline.items():
        equal(record["timeline"][k], v)
    q.close(record["timeline"]["displacement"], distance)
    q.close(record["max_displacement"], distance.max())
    q.close(record["displacement"], distance[-1])
    wrong_routes = 0
    for index in STEPS:
        state = q.weights(history, index)
        predictions = load(dest/f"{arm}_{index}.npz")
        for field in ("routes", "addresses"):
            equal(predictions[field], routes[field][index])
        result, wrong, _, _, _ = q.examine(predictions, key, test, *state, False)
        wrong_routes += wrong
        require(result == record["steps"][str(index)], f"test totals {seed} {arm} {index}")
        if seed == key and arm in PRIOR and index in q.STEPS:
            old = reference["results"][f"{seed}_Contrast"]["arms"][PRIOR[arm]]["steps"]
            require(old[str(index)] == result, "prior scores")
    late = sum(step > 48 for step in losses)
    summary = dict(first_loss=losses[0] if losses else None, upper_updates=240,
                   first_collapse=next((i for i, d in enumerate(timeline["distinct"]) if d == 1), None),
                   lost_after_release=late, final_loss=240 in losses, pre_errors=61440-count,
                   min_addresses=np.min(timeline["addresses"], 0).tolist(),
                   min_ordered=np.min(timeline["ordered"], 0).tolist(),
                   changed_updates=int(changed.sum()), selector_updates=int(clock[-1, 1]),
                   optimizer_scalars=int(clock[-1, 2]),
                   retained=bool(result["passes"] and not late and changed[48:].any()))
    require(all(record[k] == v for k, v in summary.items()), f"record {seed} {arm}")
    return wrong_routes, upper0


def run(args, spec):
    main = json.loads((args.out/"summary.json").read_text())
    reference = json.loads((args.reference/"summary.json").read_text())
    records = main["results"]
    known = json.loads((args.out/"known.json").read_text())
    require(known == {k: records[k] for k in ("11601", "11602")}, "prior stage")
    witnesses = 0
    starts = set()
    for seed, key in ORIGINS.items():
        dest = args.out/str(seed)
        calls = q.schedule(dest, seed)
        fields = q.independent_data(dest, "train", seed, 0, 240, True)
        train = q.read_lower(args, spec, fields, dest, "train", key, "Contrast")
        held = q.independent_data(dest, "held", seed, 1, 24)
        test = q.read_lower(args, spec, held, dest, "held", key, "Contrast")
        for arm in ARMS:
            record = records[str(seed)][arm]
            wrong, params = audit_arm(args, dest, reference, seed, key, arm, train, test, calls, record)
            starts.add(b"".join(params[k].tobytes() for k in sorted(params)))
            witnesses += wrong
            print(seed, arm, "verified")
    require(len(starts) == 4, "upper starts duplicated")
    for group, a, b in (("known", "11601", "11602"), ("fresh", "11701", "11702")):
        subset = [records[a], records[b]]
        passing = [s["Frozen"]["steps"]["240"]["passes"] for s in subset]
        lost = [s["Immediate"]["final_loss"] for s in subset]
        kept = [s["Delayed"]["retained"] for s in subset]
        rescued = all(passing+kept) and (lost[0] or (group == "fresh" and lost[1]))
        decision = dict(frozen=passing, immediate_loss=lost, delayed=kept, rescue=rescued)
        require(main["decisions"][group] == decision, "decision")
    return dict(addresses=12*241*192, routes=12*241*288, preupdate_records=12*240,
                held_answers=12*len(STEPS)*221184, swapped_answers=12*len(STEPS)*221184,
                missing_marker_checks=witnesses)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("setup", "run"))
    for key in ("base", "spec", "selectors", "reference", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    source = json.loads((args.out/f"{args.stage}.json").read_text())
    require(source["code_sha256"] == q.digest(Path(__file__).with_name("release_selector.py")), "runner")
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
