"""C115. Independently recover measures with NumPy and the frozen C113/C114 checks."""
from argparse import ArgumentParser, Namespace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import check_cue_endpoints as q
from check_patch_logic import load, require


def read(path):
    return json.loads(path.read_text())


def frozen_input(args, spec):
    for name, expected in spec["reference"].items():
        require(sha256((args.reference/name).read_bytes()).hexdigest() == expected, name)


def mixture(predicted, target, mode, boost):
    """Recover the likelihood and exact score derivatives directly in probability space."""
    n = len(target)
    width = 8 if mode == "Mask" else 12
    y = predicted.astype(np.float64)
    prob1 = 1 / (1+np.exp(-y[:, :, :width//2]))
    prob0 = 1 / (1+np.exp(y[:, :, :width//2]))
    weight = np.ones(12)
    weight[8] = np.exp(boost)
    weight = weight[:width]/weight[:width].sum()
    like = np.where(target[..., None], prob1[:, :, None, :], prob0[:, :, None, :])
    like = np.repeat(like, 2, axis=-1)
    likelihood = like @ weight
    d = np.zeros((n, 8, 12))
    for j in range(width):
        d[..., j] = weight[j] * (1-like[..., j]/likelihood).sum(1) / target.size
    return -np.log(likelihood), d


def verify_setup(args, spec):
    base = args.out/"upstream"
    upstream = q.setup(Namespace(base=args.base, out=base), spec)
    evidence = read(args.out/"evidence.json")
    first = read(base/"evidence.json")
    require(evidence["observations"][:upstream["checks"]] == first["observations"], "upstream observations")
    observations = evidence["observations"][upstream["checks"]:]
    pending = {(r["metric"], r["group"]): (r["value"], r["count"]) for r in observations}

    def check(metric, group, expected, n, tolerance=0):
        actual, count = pending.pop((metric, group))
        require(count == n and abs(actual-expected) <= tolerance, (metric, group, expected, actual, n, count))

    worst = 0.
    for split, n in [("even", 26), ("odd", 24)]:
        labels = load(base/f"{split}.npz")["labels"].astype(bool)
        for seed in q.DESTINATION:
            for arm in q.ARM:
                key = f"{split}_{seed}_{arm}"
                group = key.replace("_", " ")
                src = load(args.out/f"{key}_measure.npz")
                predictions = src["predictions"]
                known = load(base/f"{key}.npz")["logits"]
                np.testing.assert_allclose(known[:, :, ::2], predictions, rtol=1e-4, atol=1e-4)
                # The C114 setup check already verified all marker and cue signals.
                np.testing.assert_array_equal(predictions >= 0, labels[..., ::2])
                check("worst candidate", group, 1., n*4)
                for mode in ("Mask", "All"):
                    base_loss, gradient = mixture(predictions, labels[..., :8], mode, 0)
                    changed, _ = mixture(predictions, labels[..., :8], mode, 12)
                    stored = src[mode+"_base"]
                    stored_change = src[mode+"_altered"]
                    grad_diff = np.max(abs(gradient - src[mode+"_gradient"]))
                    discrepancy = max(abs(base_loss.mean() - stored.mean(dtype=float)), grad_diff)
                    worst = max(worst, float(discrepancy))
                    require(discrepancy <= 1e-5, "loss or gradient disagreement")
                    np.testing.assert_allclose(stored, base_loss, atol=1e-5, rtol=0)
                    np.testing.assert_allclose(stored_change, changed, atol=1e-5, rtol=0)
                    check("loss and gradient mismatch", group+" "+mode, discrepancy, n*8*12, 2e-6)
                    if mode == "Mask":
                        np.testing.assert_array_equal(stored_change, stored)
                        np.testing.assert_array_equal(gradient[..., 8:], 0.)
                        check("masked loss change", group, 0., n*16*8)
                    else:
                        require((abs(gradient[..., 8:]) > 0).all(), "diagonal score detached")
                        check("minimum all loss rise", group, (changed-base_loss).mean((0, 1)).min(),
                              n*16, 3e-6)
    require(not pending, "unverified loss observation")
    return dict(upstream=upstream, new_checks=len(observations), largest_loss_or_gradient_error=worst)


def check_training(args, seed, arm, report):
    prefix = f"{seed}_{arm}"
    before = load(args.reference/f"{prefix}_training.npz")
    masked = load(args.out/"Mask"/f"{prefix}_training.npz")
    np.testing.assert_array_equal(masked["errors"], before["errors"])
    np.testing.assert_allclose(masked["nll"], before["nll"], rtol=0, atol=1e-6)
    for mode in ("Mask", "All"):
        current = load(args.out/mode/f"{prefix}_training.npz")
        record = report["original"][mode][str(seed)][arm]
        require(current["errors"].sum() == record["live_errors"], "live mistakes")
        require(len(current["nll"]) == len(current["errors"]) == 512, "budget")
        require(np.isfinite(current["nll"]).all(), "non-finite loss")
        require(record["trainable"] == 474 and record["optimizer_scalars"] == 967, "capacity")
        require(record["frozen"] == (920 if arm == "Contrast" else 1224), "wrong frozen reader")
        for step in (0, 16, 64, 256, 512):
            name = f"{prefix}_{step}.npz"
            if mode == "Mask" or step == 0:
                reference = load(args.reference/name)
                current_weights = load(args.out/mode/name)
                require(set(reference) == set(current_weights), "parameter names")
                for k, v in reference.items():
                    np.testing.assert_array_equal(v, current_weights[k])
            require((args.out/mode/name).read_bytes() == (args.out/mode/"fresh"/name).read_bytes(),
                    "snapshot changed")
    return float(abs(before["nll"]-masked["nll"]).max())


def check_decisions(saved, scores, logits):
    """Check all winners exactly. Record score differences and empirical gaps as diagnostics."""
    require(np.isfinite(saved["scores"]).all(), "bad score")
    np.testing.assert_array_equal(saved["scores"].argmax(-1), scores.argmax(-1))
    paths = q.choices(scores)
    np.testing.assert_array_equal(paths, q.choices(saved["scores"]))
    np.testing.assert_array_equal(paths, saved["paths"])
    np.testing.assert_array_equal(paths[:, q.SWAP], saved["swapped"])
    values = q.routed(logits, paths)
    for key, reconstructed in [("logits", values), ("damaged", values[:, :, q.SWAP])]:
        np.testing.assert_allclose(saved[key], reconstructed, rtol=.0001, atol=.0001)
        np.testing.assert_array_equal(saved[key] >= 0, reconstructed >= 0)
    error = abs(saved["scores"] - scores)
    endpoints = np.sort(scores, axis=-1)
    joint = np.sort(np.stack([scores[:, :, 0, a]+scores[:, :, 1, b] for a, b in q.ROUTES], -1), -1)
    summary = dict(max_score_discrepancy=float(error.max()),
                   min_tile_gap=float((endpoints[..., -1]-endpoints[..., -2]).min()),
                   min_pair_gap=float((joint[..., -1]-joint[..., -2]).min()),
                   choices=int(paths.size*2), binary_answers=int(values.size*2))
    return paths, values >= 0, summary


def check_split(args, spec, seed, arm, split, held, report, old):
    sub = Path("fresh") if split == "fresh" else Path()
    paths = {mode: args.out/mode/sub for mode in ("Mask", "All")}
    for dest in paths.values():
        frames, bits, labels, tiles = q.rebuild(held, load(dest/f"{seed}_held.npz"))
    plane, logits = q.backbone(args, spec, seed, arm, frames)
    fixed = logits[:, :, :1] >= 0
    oracle = np.tile(np.arange(12), (120, 1))
    np.testing.assert_array_equal(q.routed(logits, oracle) >= 0, labels)
    prefix = f"{seed}_{arm}"
    checks, final = {}, {}
    for mode, folder in paths.items():
        expected = report[split][mode][str(seed)][arm]
        require(expected == read(folder/"summary.json")[str(seed)][arm], "stale split summary")
        if mode == "Mask" and split == "original":
            require(expected["steps"] == old[str(seed)][arm]["steps"], "C114 held replay")
        fitted = load(folder/f"{prefix}_pred.npz")
        saved = load(folder/f"{prefix}_board.npz")
        np.testing.assert_allclose(saved["plane"], plane, rtol=.0001, atol=.00001)
        np.testing.assert_array_equal(saved["fixed"], fixed)
        np.testing.assert_array_equal(saved["oracle"] >= 0, labels)
        np.testing.assert_array_equal(saved["oracle_paths"], oracle)
        require(expected["oracle"] == q.tally(oracle, labels, bits, labels, fixed, np.ones((120, 4))),
                "known route recovery")
        checks[mode] = {}
        for step in (0, 16, 64, 256, 512):
            weights = load(folder/f"{prefix}_{step}.npz")
            scores, address = q.route(seed, weights, tiles)
            values = {k.split("_", 1)[1]: v for k, v in fitted.items() if k.startswith(str(step)+"_")}
            selected, binary, summary = check_decisions(values, scores, logits)
            observed = q.tally(selected, binary, bits, labels, fixed, address)
            require(observed == expected["steps"][str(step)], (prefix, mode, split, step))
            checks[mode][step] = summary
            if step == 512:
                final[mode] = binary == labels
                summary["unique_paths"] = np.unique(selected, axis=0).tolist()
                summary["address_correct"] = address.sum(0).tolist()
    replay = {}
    for name, ids in q.SPLITS:
        before, after = final["Mask"][:, :, ids], final["All"][:, :, ids]
        replay[name] = dict(recovered=int((~before & after).sum()), lost=int((before & ~after).sum()))
    record = report["verdict"][arm][split][str(seed)]
    delta = {name: v["recovered"]-v["lost"] for name, v in replay.items()}
    cutoff = -1 if seed == 11401 else 20
    margin = 100*delta["sides"] >= cutoff*15360 and 100*delta["diagonals"] >= cutoff*7680
    passed = report[split]["All"][str(seed)][arm]["steps"]["512"]["passed"]
    require(record == dict(answer_gains=delta, passes_C114=passed, margin=margin, qualifies=passed and margin),
            "decision")
    return dict(checks=checks, paired_changes=replay)


def verify_run(args, spec):
    old = read(args.reference/"summary.json")
    report = read(args.out/"summary.json")
    audit = {}
    for seed in q.DESTINATION:
        train = q.regenerate(seed+10000, seed+30000, 2048, 0, True)
        seeds = {11401: ((31401, 51401), (71401, 81401)),
                 11402: ((31402, 51402), (71402, 81402))}[seed]
        datasets = dict(original=q.regenerate(*seeds[0], 120, 1), fresh=q.regenerate(*seeds[1], 120, 1))
        fingerprints = {k: sha256(v.tobytes()).hexdigest() for k, v in train.items()}
        for folder in (args.reference, args.out/"Mask", args.out/"All"):
            require(read(folder/f"{seed}_train_hashes.json") == fingerprints, "training stream")
        for key in ("positions", "cue_positions"):
            require((train[key].sum(-1)%2 == 0).all(), "even placement")
            for held in datasets.values():
                require((held[key].sum(-1)%2 == 1).all(), "odd placement")
                for positions in held[key].transpose(1, 0, 2):
                    _, counts = np.unique(positions, axis=0, return_counts=True)
                    np.testing.assert_array_equal(counts, [10]*12)
        for key in ("bg", "cue_bg"):
            fields = [*train[key], *datasets["original"][key], *datasets["fresh"][key]]
            unique = {sha256(x.tobytes()).digest() for x in fields}
            require(len(unique) == 2288, "duplicate backgrounds")
        for arm in q.ARM:
            difference = check_training(args, seed, arm, report)
            result = {"max_C114_loss_difference": difference}
            for split, held in datasets.items():
                result[split] = check_split(args, spec, seed, arm, split, held, report, old)
            audit[f"{seed}_{arm}"] = result
            print(seed, arm, "all decisions verified")
    return audit


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("stage", choices=("setup", "run"))
    for key in ("base", "spec", "reference", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    spec = read(args.spec)
    frozen_input(args, spec)
    result = verify_setup(args, spec) if args.stage == "setup" else verify_run(args, spec)
    checks = json.dumps(result, indent=2)
    (args.out/(args.stage+"_verified.json")).write_text(checks+"\n")
    print(checks if args.stage == "setup" else "Verified all checkpoints and controls")
