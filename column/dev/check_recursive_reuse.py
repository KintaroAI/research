"""Reconstruct C116 evidence, every pre-update decision and both audits using NumPy."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

import check_cue_endpoints as q
from check_patch_logic import cell, load, PAIRS, require

STEPS = [0, 24, 48, 120, 240]
SEEDS = (11601, 11602)
FAMILIES = [{0, 1}, {2, 3}, {4, 5}]
EXCHANGE = [1, 0, 3, 2, 5, 4]
ARMS = ("Reuse", "Shuffle", "Relearn", "Continue")
equal = np.testing.assert_array_equal


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def close(x, y):
    np.testing.assert_allclose(x, y, atol=1e-11, rtol=1e-11, equal_nan=False)


def family(i, j):
    return "withheld" if any({i, j}.issubset(f) for f in FAMILIES) else "practiced"


def independent_data(folder, name, seed, odd, n, train=False):
    boards = []
    for board, offset in zip("AB", ((50000, 60000) if odd else (10000, 20000))):
        start = seed+offset
        data = q.regenerate(start, start+20000, n, odd, train)
        for field in ("positions", "cue_positions"):
            for sequence in data[field].transpose(1, 0, 2):
                require((sequence.sum(-1)%2 == odd).all(), "parity")
                if not train:
                    _, counts = np.unique(sequence, axis=0, return_counts=True)
                    equal(counts, np.full(n//2, 2))
        frames, bits, labels, tiles = q.rebuild(data, load(folder/f"{name}_{board}.npz"))
        boards.append((frames, bits, labels, tiles))
    return boards


def read_lower(args, spec, boards, dest, name, seed, kind):
    cache = load(dest/f"{name}_bank.npz")
    bank = []
    for role, (images, bits, labels, tiles) in enumerate(boards):
        plane, logits = q.backbone(args, spec, seed-200, kind, images)
        messages = np.tanh(.125*logits)
        close(cache["values"][:, role], messages)
        equal(messages > 0, labels[:, :, ::2])
        marker = plane[..., 0].reshape(len(bits), 16, 2, 2, 2, 2).swapaxes(3, 4).reshape(len(bits), 16, 4, 4)
        read = marker > 0 if kind == "Linear" else marker < (18 if seed == 11601 else 0)
        hits = (read == bits[..., None]).all(-1)
        equal(cache["markers"][:, role], hits)
        require(hits.all(), "lost marker")
        key = np.argsort(q.DESTINATION[seed-200])
        equal(cache["cues"][:, role], tiles[:, key[np.array(PAIRS)]])
        bank.append((messages, hits, bits, labels[:, :, ::2], tiles))
    return bank


def selector(args, spec, seed, kind, step):
    path = args.selectors/f"{seed-200}_{kind}_{step}.npz"
    require(spec["selectors"][path.name] == digest(path), "C115 archive changed")
    return load(path)


def route(seed, weights, tiles, redirect):
    ordered, right = q.route(seed-200, weights, tiles)
    corners = [a for a, b in q.ROUTES]
    chosen = [corners.index(k) for k in q.DESTINATION[seed-200]]
    addresses = ordered[:, chosen, 0].argmax(-1)
    equal(addresses == q.DESTINATION[seed-200], right)
    scores = np.stack([ordered[:, ::2, 0, i]+ordered[:, ::2, 1, j] for i, j in q.ROUTES], -1)
    if redirect:
        scores = scores[..., q.SWAP]
    return addresses, scores


def logits(upper, a, b):
    """Independent two-value input and output order. Axes are scene, A choice, B choice, row."""
    n = len(a)
    x = np.empty((n, 6, 6, 16, 16, 2, 3))
    x[..., 0, 0] = a.transpose(0, 2, 1)[:, :, None, :, None]
    x[..., 1, 0] = b.transpose(0, 2, 1)[:, None, :, None, :]
    x[..., 1] = (-1., 1.)
    x[..., 2] = 1.
    tokens = x.reshape(-1, 2, 3)
    scores = np.concatenate([cell(chunk, chunk, "upper", upper)
                             for chunk in np.array_split(tokens, n)])
    return scores.reshape(n, 6, 6, 256, 3)


def probability(x):
    e = np.exp(x-x.max(-1, keepdims=True))
    return e/e.sum(-1, keepdims=True)


def three_way(a, b):
    return np.where(a == b, 1, np.where(a, 2, 0))


def paired_labels(bank):
    left = np.repeat(bank[0][3].transpose(0, 2, 1), 16, axis=2)
    right = np.tile(bank[1][3].transpose(0, 2, 1), (1, 1, 16))
    return left, right


def missing_marker(messages, labels, picked):
    """If an unordered route is wrong, pair assignments differing only in a missing marker."""
    witnesses = 0
    for scene, request in zip(*np.where(picked//2 != np.arange(6))):
        actual = picked[scene, request]//2
        missing = set(PAIRS[request])-set(PAIRS[actual])
        require(missing, "wrong route with no absent corner")
        index = min(missing)
        partner = np.arange(16) ^ (1 << index)
        equal(messages[scene, :, actual], messages[scene, partner, actual])
        equal(labels[scene, :, request], ~labels[scene, partner, request])
        witnesses += 1
    return witnesses


def tally(answers, swapped, labels, paths, addresses):
    left, right = labels
    n = len(left)
    report = {}
    passes = True
    for category in ("withheld", "practiced"):
        counts = dict(total=0, right=0, tables=0, exact=0, eligible=0, eligible_right=0,
                      eligible_exact=0, worst=n*64, swap_right=0, swap_original=0)
        for side in "AB":
            counts[side] = dict(original=0, changed=0, stable=0)
        for i in range(6):
            for j in range(6):
                if family(i, j) != category:
                    continue
                a, b = left[:, i], right[:, j]
                target = three_way(a, b)
                guess = answers[:, i, j]
                correct = target == guess
                for first in (False, True):
                    for second in (False, True):
                        use = (a == first) & (b == second)
                        require((use.sum(1) == 64).all(), "unbalanced table")
                        counts["worst"] = min(counts["worst"], int(correct[use].sum()))
                include = (paths[0]//2 == i)[:, i] & (paths[1]//2 == j)[:, j]
                counts["total"] += n*256
                counts["right"] += int(correct.sum())
                counts["tables"] += n
                counts["exact"] += int(correct.all(1).sum())
                counts["eligible"] += int(include.sum())
                counts["eligible_right"] += int(correct[include].sum())
                counts["eligible_exact"] += int(correct[include].all(1).sum())
                reversed_guess = swapped[:, i, j]
                counts["swap_original"] += int((reversed_guess == target).sum())
                counts["swap_right"] += int((reversed_guess == three_way(b, a)).sum())
                for k, (u, v) in zip("AB", ((EXCHANGE[i], j), (i, EXCHANGE[j]))):
                    changed = three_way(left[:, u], right[:, v]) != target
                    require((changed.sum(1) == 128).all(), "complement count")
                    altered = answers[:, u, v]
                    counts[k]["original"] += int((altered == target).sum())
                    counts[k]["changed"] += int((altered[changed] != guess[changed]).sum())
                    counts[k]["stable"] += int((altered[~changed] == guess[~changed]).sum())
        report[category] = counts
        total = counts["total"]
        passes &= (100*counts["right"] >= 99*total and 100*counts["worst"] >= 95*n*64
                   and 100*counts["exact"] >= 96*counts["tables"] and 100*counts["swap_right"] >= 99*total)
        for side in "AB":
            row = counts[side]
            passes &= (48*total <= row["original"]*100 <= 52*total
                       and 100*min(row["stable"], row["changed"]) >= 49*total)
    report["addresses"] = [int(hits.sum()) for hits in addresses]
    report["ordered"] = [int((path == np.arange(0, 12, 2)).sum()) for path in paths]
    report["unordered"] = [int((path//2 == np.arange(6)).sum()) for path in paths]
    report["changed_routes"] = [int((path[:, EXCHANGE]//2 != path//2).sum()) for path in paths]
    passes &= min(report["ordered"])*100 >= 99*n*6 and min(report["addresses"])*100 >= 99*n*4
    return dict(**report, passes=bool(passes))


def examine(saved, seed, bank, upper, router, redirect):
    paths, hits = [], []
    witnesses = 0
    for board, (messages, _, _, labels, tiles) in enumerate(bank):
        addresses, scores = route(seed, router, tiles, redirect and board == 0)
        close(saved["scores"][:, board], scores)
        equal(saved["addresses"][:, board], addresses)
        picked = scores.argmax(-1)
        equal(saved["routes"][:, board], picked)
        equal(saved["scores"][:, board].argmax(-1), picked)
        witnesses += missing_marker(messages, labels, picked)
        paths.append(picked)
        hits.append(addresses == q.DESTINATION[seed-200])
    first, second = bank[0][0], bank[1][0]
    forward = logits(upper, first, second)
    backward = logits(upper, second, first)
    n = len(first)
    i, j = paths
    scenes = np.arange(n)[:, None, None]
    answers = forward.argmax(-1)[scenes, i[:, :, None]//2, j[:, None, :]//2]
    transposed = backward.argmax(-1)[scenes, j[:, None, :]//2, i[:, :, None]//2]
    swapped = transposed.reshape(n, 6, 6, 16, 16).swapaxes(3, 4).reshape(n, 6, 6, 256)
    equal(saved["answers"], answers.transpose(0, 3, 1, 2))
    equal(saved["swapped"], swapped.transpose(0, 3, 1, 2))
    result = tally(answers, swapped, paired_labels(bank), paths, hits)
    return result, witnesses, forward, paths, hits


def setup(args, spec):
    raw = json.loads((args.out/"evidence.json").read_text())
    require(raw["spec_sha256"] == digest(args.spec), "incorrect spec")
    observed = {(r["metric"], r["group"]): (r["value"], r["count"]) for r in raw["observations"]}
    count = len(observed)
    require(count == len(raw["observations"]), "duplicate observation")
    oracle = {"upper."+k: v for k, v in load(args.out/"oracle.npz").items()}
    scored = 0

    def check(key, context, expected, n):
        value, denominator = observed.pop((key, context))
        close(value, expected)
        require(denominator == n, "denominator")

    for odd, (split, n) in enumerate((("even", 26), ("odd", 24))):
        boards = independent_data(args.out, split, 11600, odd, n)
        check("pose multiplicity", split, 2, 8*n)
        for seed in SEEDS:
            for kind in q.ARM:
                group = f"{split} {seed} {kind}"
                name = group.replace(" ", "_")
                bank = read_lower(args, spec, boards, args.out, name, seed, kind)
                router = selector(args, spec, seed, kind, 512)
                saved = load(args.out/(name+".npz"))
                result, wrong, raw, paths, hits = examine(saved, seed, bank, oracle, router, False)
                require(not wrong and result["passes"], "incomplete oracle")
                uniform = load(args.out/(name+"_uniform.npz"))["probabilities"]
                direct = probability(raw).mean((1, 2))
                close(uniform, direct)
                check("maximum probability discrepancy", group, abs(uniform-direct).max(), n*256)
                for i, side in enumerate("AB"):
                    context = group+" "+side
                    messages, markers, bits, labels, _ = bank[i]
                    check("marker groups", context, markers.mean((0, 1)).min(), n*16)
                    check("cue addresses", context, hits[i].mean(0).min(), n)
                    check("ordered routes", context, (paths[i] == np.arange(0, 12, 2)).mean(0).min(), n)
                    hit = np.repeat((messages > 0) == labels, 2, axis=-1)
                    check("comparisons", context, np.min(q.minimum_groups(hit, bits))/(4*n), 4*n)
                    check("minimum absolute signal", context, abs(messages).min(), n*16*6)
                for category in ("withheld", "practiced"):
                    row = result[category]
                    context = group+" "+category
                    total = row["total"]
                    scored += total
                    check("worst upper group", context, row["worst"]/(n*64), n*64)
                    check("swapped answers", context, row["swap_right"]/total, total)
                    check("equal-only accuracy", context, .5, total)
                    for k in "AB":
                        check(k+" exchanged accuracy", context, row[k]["original"]/total, total)
                    weakest = min(row[k][change] for k in "AB" for change in ("changed", "stable"))
                    check("weakest complement response", context, 2*weakest/total, total//2)
                print(group, "passed")
    require(not observed, "unexpected evidence")
    return dict(observations=count, oracle_answers=scored, swapped_answers=scored)


def schedule(folder, seed):
    requested = [(i, j) for i in range(6) for j in range(6) if family(i, j) == "practiced"]
    generator = np.random.Generator(np.random.PCG64(seed))
    calls = np.array([requested[i] for _ in range(10) for i in generator.permutation(24)])
    equal(np.load(folder/"schedule.npy"), calls)
    equal(np.bincount(calls[:, 0]), np.full(6, 40))
    equal(np.bincount(calls[:, 1]), np.full(6, 40))
    return calls


def weights(history, index):
    upper = {k: v[index] for k, v in history.items() if k.startswith("upper.")}
    router = {k[7:]: v[index] for k, v in history.items() if k.startswith("router.")}
    return upper, router


def prequential(bank, calls, history, seed, archive, redirect):
    lhs, rhs = paired_labels(bank)
    require(archive.shape == (240, 7), "pre-update records")
    for step, (i, j) in enumerate(calls):
        upper, router = weights(history, step)
        raw = logits(upper, bank[0][0][step:step+1], bank[1][0][step:step+1])[0]
        left = route(seed, router, bank[0][4][step:step+1], redirect)[1][0, i]
        right = route(seed, router, bank[1][4][step:step+1], False)[1][0, j]
        routes = np.outer(probability(left), probability(right)).reshape(6, 2, 6, 2).sum((1, 3))
        y = three_way(lhs[step, i], rhs[step, j])
        marginal = (probability(raw)*routes[:, :, None, None]).sum((0, 1))
        nll = -np.log(marginal[np.arange(256), y]).mean()
        a, b = left.argmax(), right.argmax()
        hit = (raw[a//2, b//2].argmax(-1) == y).sum()
        equal(archive[step, :6], [step, i, j, a, b, hit])
        close(archive[step, 6], nll)
    return int(archive[:, 5].sum())


def verify_state(history, starting, learned, record, ref):
    upper, router = weights(history, 0)
    require(set(router) == set(starting), "unexpected router parameters")
    require(set(upper) == set(ref), "unexpected upper parameters")
    for k, v in upper.items():
        equal(ref[k], v)
    for k, v in router.items():
        equal(starting[k], v)
        if not learned:
            equal(history["router."+k], np.broadcast_to(v, (241, *v.shape)))
    require(all(len(v) == 241 and np.isfinite(v).all() for v in history.values()), "weight history")
    sizes = dict(upper=sum(v.size for v in upper.values()), router=sum(v.size for v in router.values()))
    count = sizes["upper"]+learned*sizes["router"]
    require(record["sizes"] == sizes and record["trainable"] == count, "model sizes")
    require(record["adam_scalars"] == 2*count+len(upper)+learned*len(router), "optimizer count")


def compare(scores):
    early = {k: row["steps"]["48"]["withheld"]["right"] for k, row in scores.items()}
    diff = {k: early["Reuse"]-v for k, v in early.items() if k != "Reuse"}
    threshold = early["Reuse"]*100 >= 95*73728
    test = min(diff["Shuffle"], diff["Relearn"])*10 >= 73728
    return dict(final={k: row["steps"]["240"]["passes"] for k, row in scores.items()},
                advantage=threshold and test, gains=diff)


def run(args, spec):
    summary = json.loads((args.out/"summary.json").read_text())
    total, before, witness, lower = 0, 0, 0, 0
    for seed in SEEDS:
        folder = args.out/str(seed)
        calls = schedule(folder, seed)
        train = independent_data(folder, "train", seed, 0, 240, True)
        held = independent_data(folder, "held", seed, 1, 24)
        ref = None
        for kind in q.ARM:
            name = f"{seed}_{kind}"
            dest = folder/kind
            training = read_lower(args, spec, train, dest, "train", seed, kind)
            test = read_lower(args, spec, held, dest, "held", seed, kind)
            lower += (240+24)*2*16*6
            group = summary["results"][name]
            require(group["lower_size"] == (920 if kind == "Contrast" else 1224), "backbone size")
            for arm in ARMS:
                stats = group["arms"][arm]
                history = load(dest/f"{arm}_history.npz")
                original = selector(args, spec, seed, kind, 0 if arm == "Relearn" else 512)
                if ref is None:
                    ref = weights(history, 0)[0]
                verify_state(history, original, arm in ("Relearn", "Continue"), stats, ref)
                archive = np.load(dest/f"{arm}_pre.npy")
                correct = prequential(training, calls, history, seed, archive, arm == "Shuffle")
                require(stats["labels"] == 61440 and stats["pre_right"] == correct, "training total")
                before += 61440
                for step in STEPS:
                    upper, router = weights(history, step)
                    saved = load(dest/f"{arm}_{step}.npz")
                    check, wrong, _, _, _ = examine(saved, seed, test, upper, router, arm == "Shuffle")
                    require(check == stats["steps"][str(step)], f"held metrics {name} {arm} {step}")
                    total += 221184
                    witness += wrong
                print(name, arm, "passed")
            require(compare(group["arms"]) == summary["decisions"][name], "verdict")
    return dict(lower_comparisons=lower, preupdate_answers=before, preupdate_losses=before//256,
                held_answers=total, swapped_answers=total, missing_marker_checks=witness)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("setup", "run"))
    for key in ("base", "spec", "selectors", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    source = json.loads((args.out/f"{args.stage}.json").read_text())
    require(source["code_sha256"] == digest(Path(__file__).with_name("recursive_reuse.py")), "runner")
    require(source["spec_sha256"] == digest(args.spec), "specification")
    start = time.process_time()
    report = setup(args, spec) if args.stage == "setup" else run(args, spec)
    report.update(cpu_seconds=time.process_time()-start, verifier=digest(Path(__file__)))
    print(report)
    target = args.out/f"{args.stage}_verified.json"
    if target.exists():
        old = json.loads(target.read_text())
        for k in report.keys()-{"cpu_seconds"}:
            require(old[k] == report[k], "audit changed")
    else:
        target.write_text(json.dumps(report, indent=2)+"\n")
