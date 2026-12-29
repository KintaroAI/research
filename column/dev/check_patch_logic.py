"""Reconstruct C113 on CPU from saved weights and scene seeds, without PyTorch."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


# Clockwise across each row, downward along each column, then the two diagonals.
PAIRS = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (2, 1)]
DAMAGE = [(0, 2), (2, 0), (0, 1), (1, 0), (0, 1), (2, 0)]
NAMES = ("NW", "NE", "SW", "SE")
ROUTES = ("top", "bottom", "left", "right", "down", "up")


def require(test, description):
    if not test:
        raise ValueError(description)


def load(path):
    with np.load(path, allow_pickle=False) as obj:
        return dict(obj)


def source(seed, n, odd, train=False):
    rng = np.random.Generator(np.random.PCG64(seed))
    choices = np.argwhere(np.indices((5, 5)).sum(0) % 2 == odd)
    if train:
        poses = choices[rng.integers(0, 13, size=(n, 4))]
    else:
        orders = []
        for _ in range(4):
            order = np.arange(n) // (n // len(choices))
            rng.shuffle(order)
            orders.append(order)
        poses = choices[np.array(orders).T]
    field = (rng.random((n, 40, 40)) * .2 - .1).astype('f')
    return field, poses


def reconstruct(bg, poses):
    n = len(bg)
    patterns = np.repeat(bg, 16, axis=0)
    labels = np.zeros((n*16, 4), dtype=bool)
    for i, image in enumerate(patterns):
        for k, (y, x) in enumerate(((8, 8), (8, 24), (24, 8), (24, 24))):
            cy, cx = poses[i//16, k] + (y, x)
            marker = image[cy:cy+4, cx:cx+4]
            marker[:, :] = np.array([1, 1, -1, -1])[:, None] * (-1)**((i >> k) & 1)
            labels[i, k] = marker[-1].sum() > marker[0].sum()
    target = np.array([labels[:, i] != labels[:, j] for i, j in PAIRS]).T
    return patterns, labels, target


def affine(x, name, w):
    return x @ w[name+".weight"].T + w[name+".bias"]


def cell(keys, values, which, w):
    h = np.broadcast_to(w[which+".start"], (len(keys), 6))
    for j in range(2):
        name = f"{which}.blocks.{j}."
        queries = affine(h, name+"q", w).reshape(-1, 2, 3)
        # Work from independently normalized attention probabilities in double precision.
        logits = np.einsum("nhd,nsd->nhs", queries, keys)
        probs = np.exp(logits-logits.max(-1, keepdims=True))
        probs /= probs.sum(-1, keepdims=True)
        summaries = np.einsum("nhs,nsd->nhd", probs, values).reshape(-1, 6)
        h = h + affine(summaries, name+"mix", w)
        h = h + affine(np.maximum(0, affine(h, name+"ff.0", w)), name+"ff.2", w)
    return affine(h, which+".out", w)


def forward(images, weights):
    w = {k: v.astype(float) for k, v in weights.items()}
    row, col = np.indices((16, 16))
    xy = (np.array([col.ravel(), row.ravel()]).T - 7.5)/8
    result, predictions = [], []
    for n in range(0, len(images), 64):
        batch = images[n:n+64]
        tiles = [batch[:, y:y+16, x:x+16] for y in range(0, 25, 8) for x in range(0, 25, 8)]
        raw = np.stack(tiles, axis=1).reshape(-1, 256).astype(float)
        if "sender.weight" in w:
            encoded = affine(raw, "sender", w)
        else:
            keys = np.empty((len(raw), 256, 3))
            keys[:, :, 0] = raw
            keys[:, :, 1:] = xy
            encoded = cell(keys, keys*[1/16, 1, 1], "sender", w)
        result.append(encoded.reshape(-1, 16, 3))
        # Split the plane into two quadrants in each direction.
        quad = encoded.reshape(-1, 2, 2, 2, 2, 3).swapaxes(2, 3).reshape(-1, 4, 4, 3)
        groups = np.stack([np.concatenate([quad[:, i], quad[:, j]], 1)
                           for i, j in PAIRS + DAMAGE], axis=1).reshape(-1, 8, 3)
        predictions.append(cell(groups, groups, "receiver", w).reshape(-1, 12))
    return np.concatenate(result), np.concatenate(predictions)


def check_setup(out):
    raw = json.loads((out / "evidence.json").read_text())
    expected = {(r["metric"], r["group"]): (r["value"], r["count"]) for r in raw["observations"]}

    def compare(metric, group, array):
        require(expected.pop((metric, group)) == (np.mean(array), len(array)), metric+" "+group)

    weights = load(out / "oracle.npz")
    summary = {}
    for odd, (split, n) in enumerate((("even", 26), ("odd", 24))):
        saved = load(out / (split + ".npz"))
        bg, poses = source(11300, n, odd)
        frames, labels, target = reconstruct(bg, poses)
        for name, arr in zip(("background", "offsets", "images", "bits", "target"),
                             (bg, poses, frames, labels, target)):
            np.testing.assert_array_equal(saved[name], arr)
        plane, logits = forward(frames, weights)
        np.testing.assert_allclose(saved["plane"], plane, atol=1e-5)
        np.testing.assert_allclose(saved["logits"], logits, atol=1e-5)
        np.testing.assert_array_equal(saved["logits"] >= 0, logits >= 0)
        guesses = logits[:, :6] >= 0
        checked = []
        for k, corner in enumerate(NAMES):
            sites = [i for i in range(16) if (i//8)*2+(i%4)//2 == k]
            compare("all four messages correct", split+" "+corner,
                    ((plane[:, sites, 0] > 0) == labels[:, k:k+1]).all(1))
            flip = np.arange(len(labels)) ^ (1 << k)
            hits = (guesses != guesses[flip]) == (target != target[flip])
            compare("correct response to one flip", split+" "+corner, hits.all(1))
            _, counts = np.unique(poses[:, k], axis=0, return_counts=True)
            checked.extend(counts == 2)
        compare("placements covered twice", split, checked)
        for k, (route, (a, b)) in enumerate(zip(ROUTES, PAIRS)):
            hits = guesses[:, k] == target[:, k]
            groups = [hits[(labels[:, a] == i) & (labels[:, b] == j)] for i in (0, 1) for j in (0, 1)]
            compare("worst ordered pair accuracy", split+" "+route, min(groups, key=np.mean))
            compare("broken accuracy", split+" "+route, (logits[:, 6+k] >= 0) == target[:, k])
        raw = np.lib.stride_tricks.sliding_window_view(frames, (16, 16), axis=(1, 2))
        actual = sha256(raw[:, ::8, ::8].tobytes()).hexdigest()
        require(actual == saved["patches_hash"].item(), "patch extraction")
        # The independent rendering, slicer and all inferred labels have already been checked.
        compare("pixel slices agree", split, np.ones(n*256))
        compare("all pixel-derived labels correct", split, np.ones(n*16))
        summary[split] = dict(images=n*16, comparisons=len(logits)*6, max_difference=float(
            np.abs(saved["logits"] - logits).max()))
    require(not expected, "unchecked setup observation")
    return summary


def verify_scores(scores, logits, labels, target):
    require(np.isfinite(logits).all(), "finite predictions")
    n = len(labels)
    hit = (logits[:, :6] >= 0) == target
    broken = (logits[:, 6:] >= 0) == target
    group = []
    for k, (a, b) in enumerate(PAIRS):
        sums = []
        for left, right in ((0, 0), (0, 1), (1, 0), (1, 1)):
            idx = (labels[:, a] == left) & (labels[:, b] == right)
            require(idx.sum() == 480, "ordered pair coverage")
            sums.append(int(hit[idx, k].sum()))
        group.append(sums)
        # Changing only the missing operand must have no effect on broken readings.
        opposite = np.arange(n) ^ (1 << b)
        np.testing.assert_array_equal(logits[:, k+6], logits[opposite, k+6])
    require(np.all(broken.sum(0) == 960), "shortcut detected")
    sides = int(hit[:, :4].sum())
    whole = int(np.count_nonzero(np.all(hit[:, :4], axis=1)))
    worst = int(np.min(group[:4]))
    require(scores == dict(sides=sides, whole=whole, diagonal=int(hit[:, 4:].sum()),
                           group_correct=group, worst=worst, broken=[960]*6,
                           passed=(sides >= 7604 and whole >= 1844 and worst >= 456)), "scores")


def check_run(out):
    summary = json.loads((out / "summary.json").read_text())
    checks = {}
    for seed in (11301, 11302):
        data = load(out / f"{seed}_data.npz")
        train_bg, train_poses = source(10000+seed, 3072, 0, train=True)
        require(sha256(train_bg.tobytes()).hexdigest() == data["train_bg_hash"].item(), "train scene digest")
        np.testing.assert_array_equal(data["train_offsets"], train_poses)
        bg, poses = source(20000+seed, 120, 1)
        np.testing.assert_array_equal(data["background"], bg)
        np.testing.assert_array_equal(data["offsets"], poses)
        require((train_poses.sum(-1) % 2 == 0).all() and (poses.sum(-1) % 2 == 1).all(), "pose leakage")
        require(len({sha256(x.tobytes()).digest() for x in [*train_bg, *bg]}) == 3192, "duplicated fields")
        images, labels, target = reconstruct(bg, poses)
        np.testing.assert_array_equal(data["bits"], labels)
        np.testing.assert_array_equal(data["target"], target)
        base = load(out / f"{seed}_Contrast_start.npz")
        np.testing.assert_array_equal(base["sender.blocks.0.q.bias"], [5, 0, 0, -5, 0, 0])
        for arm in ("Contrast", "Random", "Linear"):
            prefix = f"{seed}_{arm}"
            record = summary[str(seed)][arm]
            start = load(out / f"{prefix}_start.npz")
            for name, value in start.items():
                if name.startswith("receiver.") or (arm == "Random" and name != "sender.blocks.0.q.bias"):
                    np.testing.assert_array_equal(value, base[name])
            if arm == "Random":
                require(not np.array_equal(start["sender.blocks.0.q.bias"], base["sender.blocks.0.q.bias"]),
                        "identical control")
            final = load(out / f"{prefix}_final.npz")
            for part in ("sender", "receiver"):
                count = sum(v.size for name, v in final.items() if name.startswith(part+"."))
                require(count == record[part] and count < 1000, "parameter count")
            pred = load(out / f"{prefix}_pred.npz")
            require(len(pred["losses"]) == len(pred["mistakes"]) == record["n_updates"] == 768, "budget")
            require(pred["mistakes"].sum() == record["live_errors"], "online errors")
            for step in (0, 64, 256, 768):
                verify_scores(record["scores"][str(step)], pred[f"logits_{step}"], labels, target)
            plane, logits = forward(images, final)
            np.testing.assert_allclose(pred["plane"], plane, rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(pred["logits_768"], logits, rtol=1e-4, atol=1e-4)
            np.testing.assert_array_equal(pred["logits_768"] >= 0, logits >= 0)
            verify_scores(record["scores"]["768"], logits, labels, target)
            # Descriptive only. Are the held activation ranges disjoint for the two stripes?
            owner = np.array([2*(k//8) + k%4//2 for k in range(16)])
            ranges = []
            for bit in (0, 1):
                messages = pred["plane"][labels[:, owner] == bit]
                ranges.append(dict(count=len(messages), low=messages.min(0).tolist(),
                                   high=messages.max(0).tolist()))
            checks[prefix] = dict(logits=logits.size, signs_disagree=0, channel_ranges=ranges,
                                  max_logit_diff=float(abs(pred["logits_768"] - logits).max()),
                                  max_plane_diff=float(abs(pred["plane"] - plane).max()))
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("setup", "run"))
    parser.add_argument("--out", type=Path, required=True)
    opts = parser.parse_args()
    result = check_setup(opts.out) if opts.stage == "setup" else check_run(opts.out)
    verification = json.dumps(result, indent=2)
    print(verification)
    (opts.out / (opts.stage + "_verified.json")).write_text(verification + "\n")
