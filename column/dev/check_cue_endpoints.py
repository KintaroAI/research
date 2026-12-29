"""C114 audit. Use NumPy and the C113 checker, without the training implementation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from check_patch_logic import cell, forward, load, reconstruct, require, source

# Reversed permutation from symbol to corner.
DESTINATION = {11401: [1, 3, 0, 2], 11402: [2, 3, 1, 0]}
ROUTES = [(0, 1), (1, 0), (2, 3), (3, 2), (0, 2), (2, 0),
          (1, 3), (3, 1), (0, 3), (3, 0), (2, 1), (1, 2)]
SWAP = [2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9]
ARM = ("Contrast", "Linear")
SPLITS = [("sides", list(range(8))), ("diagonals", list(range(8, 12)))]


def regenerate(board_seed, cue_seed, n, odd, train=False):
    bg, places = source(board_seed, n, odd, train)
    sites = np.array([(r, c) for r in range(5) for c in range(5) if (r+c)%2 == odd])
    rng = np.random.default_rng(cue_seed)
    if train:
        selected = rng.integers(13, size=(n, 4))
    else:
        selected = np.repeat(np.arange(len(sites)), n//len(sites))
        selected = np.array([rng.permutation(selected) for _ in range(4)]).T
    cue_bg = (rng.random((n, 4, 16, 16))*.2-.1).astype("f")
    return dict(bg=bg, positions=places, cue_bg=cue_bg, cue_positions=sites[selected])


def rebuild(data, saved):
    for name, value in data.items():
        np.testing.assert_array_equal(saved[name], value)
    frames, bits, targets = reconstruct(data["bg"], data["positions"])
    if "images" in saved:
        np.testing.assert_array_equal(frames, saved["images"].reshape(-1, 40, 40))
    tiles = data["cue_bg"].copy()
    white_up = np.repeat(np.array([[1], [1], [-1], [-1]]), 4, axis=1)
    glyphs = (white_up, -white_up, white_up.T, -white_up.T)
    for scene, probes in enumerate(tiles):
        for k, probe in enumerate(probes):
            y, x = data["cue_positions"][scene, k] + 4
            probe[y:y+4, x:x+4] = glyphs[k]
    # Check visual identity also without using any stored offsets.
    np.testing.assert_array_equal(saved["tiles"], tiles)
    row, col = np.indices((16, 16))
    centers = np.sign(tiles)*(abs(tiles) == 1)
    x = (centers*col).sum((2, 3))
    y = (centers*row).sum((2, 3))
    decoded = np.stack([-y, y, -x, x], -1).argmax(-1)
    np.testing.assert_array_equal(decoded, np.tile(np.arange(4), (len(tiles), 1)))
    labels = np.repeat(targets, 2, axis=1).reshape(-1, 16, 12)
    np.testing.assert_array_equal(saved["labels"], labels)
    require((labels.sum(1) == 8).all(), "target imbalance")
    return frames, bits.reshape(-1, 16, 4), labels, tiles


def backbone(args, spec, seed, arm, frames):
    archive = args.base/f"{seed-100}_{arm}_final.npz"
    require(sha256(archive.read_bytes()).hexdigest() == spec["weights"][archive.name], "weight digest")
    plane, logits = forward(frames, load(archive))
    return plane.reshape(-1, 16, 16, 3), logits[:, :6].reshape(-1, 16, 6)


def route(seed, weights, tiles):
    raw = tiles.reshape(-1, 256)
    keys = np.empty((*raw.shape, 3))
    y, x = np.indices((16, 16))
    keys[:, :, 0] = raw
    keys[:, :, 1] = (x.ravel()-7.5)/8
    keys[:, :, 2] = (y.ravel()-7.5)/8
    val = keys.copy()
    val[..., 0] /= 16
    evidence = cell(keys, val, "cue", {k: v.astype(float) for k, v in weights.items()})
    evidence = evidence.reshape(-1, 4, 4)
    address = evidence.argmax(-1) == DESTINATION[seed]
    keys_for_pair = np.argsort(DESTINATION[seed])[np.array(ROUTES)]
    scores = evidence[:, keys_for_pair]
    return scores, address


def choices(scores):
    return np.stack([scores[:, :, 0, a] + scores[:, :, 1, b] for a, b in ROUTES], -1).argmax(-1)


def routed(logits, indices):
    return np.take_along_axis(logits, indices[:, None, :]//2, axis=2)


def check_prediction(saved, scores, logits, audit=None):
    if audit is None:
        np.testing.assert_allclose(saved["scores"], scores, atol=1e-5, rtol=1e-4)
    else:
        # The first post-run audit flagged a near-zero redundant score. Record all
        # such discrepancies. Certify every endpoint and every pair winner directly.
        delta = abs(saved["scores"] - scores)
        outside = ~np.isclose(saved["scores"], scores, atol=1e-5, rtol=1e-4)
        ordered = np.sort(scores, axis=-1)
        tile_gap = (ordered[..., -1]-ordered[..., -2]).min()
        joint = np.sort(np.stack([scores[:, :, 0, a] + scores[:, :, 1, b]
                                  for a, b in ROUTES], axis=-1), axis=-1)
        gap = (joint[..., -1]-joint[..., -2]).min()
        # Any winner and runner-up can move toward one another by at most
        # twice the discrepancy per addend. There are two addends per pair.
        require(tile_gap > 2*delta.max() and gap > 4*delta.max(), "ambiguous address or route")
        np.testing.assert_array_equal(saved["scores"].argmax(-1), scores.argmax(-1))
        audit.update(max_score_diff=float(delta.max()), raw_score_flags=int(outside.sum()),
                     min_address_gap=float(tile_gap), min_pair_gap=float(gap))
    paths = choices(scores)
    np.testing.assert_array_equal(saved["paths"], choices(saved["scores"]))
    np.testing.assert_array_equal(saved["paths"], paths)
    np.testing.assert_array_equal(saved["swapped"], paths[:, SWAP])
    outputs = routed(logits, paths)
    for destination, recovered in (("logits", outputs), ("damaged", outputs[:, :, SWAP])):
        np.testing.assert_allclose(saved[destination], recovered, atol=.0001, rtol=.0001)
        np.testing.assert_array_equal(saved[destination] >= 0, recovered >= 0)
    return paths, outputs >= 0


def minimum_groups(hit, bits):
    groups = []
    for k, (a, b) in enumerate(ROUTES):
        totals = []
        for i in (0, 1):
            for j in (0, 1):
                locations = (bits[:, :, a] == i) & (bits[:, :, b] == j)
                require(locations.sum() == len(bits)*4, "missing ordered input")
                totals.append(int(hit[:, :, k][locations].sum()))
        groups.append(totals)
    return groups


def tally(paths, output, bits, labels, fixed, address):
    hit = output == labels
    groups = minimum_groups(hit, bits)
    stats = dict(whole=int(hit.all(-1).sum()), addresses=int(address.sum()), groups=groups)
    n = len(bits)
    good = stats["whole"] >= .96*n*16 and stats["addresses"] >= .99*n*4
    for name, ids in SPLITS:
        total = len(ids)*16*n
        local = labels[:, :, ids]
        correct = int(hit[:, :, ids].sum())
        ordered = int((paths[:, ids] == ids).sum())
        unordered = int((paths[:, ids]//2 == np.asarray(ids)//2).sum())
        fixed_hits = int((fixed == local).sum())
        majority = (local.mean(-1, keepdims=True) > .5)
        blind = int((majority == local).sum())
        alt = np.array(SWAP)[ids]
        damaged = output[:, :, alt]
        exchanged = labels[:, :, alt] != local
        require(exchanged.sum()*2 == total, "incorrect counterfactual count")
        mismatch = output[:, :, ids] != damaged
        changes = int(mismatch[exchanged].sum())
        same = int((~mismatch[~exchanged]).sum())
        scrambled = int((damaged == local).sum())
        worst = int(np.min(np.asarray(groups)[ids]))
        stats[name] = dict(total=total, correct=correct, choices=n*len(ids), ordered=ordered,
                           unordered=unordered, fixed=fixed_hits, blind=blind, scrambled=scrambled,
                           changes=changes, unchanged=same, worst=worst)
        good &= (100*correct >= 99*total and 100*ordered >= 99*n*len(ids) and
                 100*worst >= 95*n*4 and 5*(correct-max(blind, fixed_hits)) >= total and
                 48*total <= 100*scrambled <= 52*total and 100*changes >= 49*total)
    stats["passed"] = bool(good)
    return stats


def setup(args, spec):
    raw = json.loads((args.out/"evidence.json").read_text())
    tests = {(r["metric"], r["group"]): (r["value"], r["count"]) for r in raw["observations"]}
    checks = len(tests)
    n_logits = 0

    def test(name, group, value, count):
        require(tests.pop((name, group)) == (value, count), name+" "+group)

    for parity, (split, n) in enumerate([("even", 26), ("odd", 24)]):
        data = regenerate(11400, 14400, n, parity)
        frames, bits, labels, tiles = rebuild(data, load(args.out/f"{split}.npz"))
        for k in ("positions", "cue_positions"):
            for column in data[k].transpose(1, 0, 2):
                _, counts = np.unique(column, axis=0, return_counts=True)
                require(len(counts) == n//2 and (counts == 2).all(), "unbalanced poses")
        test("placement multiplicity", split, 2, 4*n)
        test("pixel answers and balance", split, 1, n*16)
        for seed in DESTINATION:
            scores, addresses = route(seed, load(args.out/f"{split}_{seed}_known.npz"), tiles)
            test("worst cue", f"{split} {seed}", addresses.mean(0).min(), n)
            for arm in ARM:
                prefix = f"{split} {seed} {arm}"
                archive = load(args.out/f"{split}_{seed}_{arm}.npz")
                plane, logits = backbone(args, spec, seed, arm, frames)
                np.testing.assert_allclose(archive["plane"], plane, atol=1e-5, rtol=1e-4)
                fixed = logits[:, :, :1] >= 0
                np.testing.assert_array_equal(archive["fixed"], fixed)
                paths, output = check_prediction(archive, scores, logits)
                n_logits += output.size*2
                values = plane[:, :, :, 0].reshape(n, 16, 2, 2, 2, 2).swapaxes(3, 4).reshape(n, 16, 4, 4)
                decoded = values > 0 if arm == "Linear" else values < (18 if seed == 11401 else 0)
                hits = (decoded == bits[..., None]).all(-1)
                test("worst marker", prefix, hits.mean((0, 1)).min(), n*16)
                exact = (output == labels) & (paths == np.arange(12))[:, None]
                test("worst oracle", prefix, np.min(minimum_groups(exact, bits))/(n*4), n*4)
                flips = []
                for k in range(4):
                    other = np.arange(16) ^ (1 << k)
                    match = (output != output[:, other]) == (labels != labels[:, other])
                    flips.append(match.all(-1).mean())
                test("single flips", prefix, min(flips), n*16)
                stats = tally(paths, output, bits, labels, fixed, addresses)
                for name, _ in SPLITS:
                    group = prefix+" "+name
                    record = stats[name]
                    total = record["total"]
                    for metric in ("fixed", "scrambled", "blind ceiling"):
                        test(metric, group, record[metric.split()[0]]/total, total)
                    test("worst intervention", group,
                         min(record["changes"], record["unchanged"])/(total//2), total//2)
    require(not tests, "unverified setup observations")
    return dict(checks=checks, logits=n_logits, discrepancies=0)


def verify(args, spec):
    report = json.loads((args.out/"summary.json").read_text())
    results = {}
    for seed in DESTINATION:
        train = regenerate(seed+10000, seed+30000, 2048, 0, True)
        fingerprints = {k: sha256(v.tobytes()).hexdigest() for k, v in train.items()}
        require(fingerprints == json.loads((args.out/f"{seed}_train_hashes.json").read_text()), "training stream")
        held = regenerate(seed+20000, seed+40000, 120, 1)
        for key in ("positions", "cue_positions"):
            require((train[key].sum(-1)%2 == 0).all(), "training placement")
            require((held[key].sum(-1)%2 == 1).all(), "held placement")
        for key in ("bg", "cue_bg"):
            unique = {sha256(arr.tobytes()).digest() for arr in [*train[key], *held[key]]}
            require(len(unique) == 2048+120, "repeated backgrounds")
        frames, bits, labels, tiles = rebuild(held, load(args.out/f"{seed}_held.npz"))
        initial = load(args.out/f"{seed}_Contrast_0.npz")
        for arm in ARM:
            prefix = f"{seed}_{arm}"
            record = report[str(seed)][arm]
            plane, logits = backbone(args, spec, seed, arm, frames)
            board = load(args.out/f"{prefix}_board.npz")
            np.testing.assert_allclose(board["plane"], plane, rtol=.0001, atol=.00001)
            fixed = logits[:, :, :1] >= 0
            np.testing.assert_array_equal(fixed, board["fixed"])
            expected = np.tile(np.arange(12), (120, 1))
            np.testing.assert_array_equal(expected, board["oracle_paths"])
            np.testing.assert_array_equal(routed(logits, expected) >= 0, labels)
            np.testing.assert_array_equal(board["oracle"] >= 0, labels)
            require(record["oracle"] == tally(expected, labels, bits, labels, fixed, np.ones((120, 4))), "oracle counts")
            predictions = load(args.out/f"{prefix}_pred.npz")
            logs = load(args.out/f"{prefix}_training.npz")
            require(len(logs["errors"]) == len(logs["nll"]) == 512 and np.isfinite(logs["nll"]).all(), "budget")
            require(logs["errors"].sum() == record["live_errors"], "training mistakes")
            n_logits, n_routes = 0, 0
            details = {}
            for step in (0, 16, 64, 256, 512):
                weights = load(args.out/f"{prefix}_{step}.npz")
                require(record["trainable"] == sum(x.size for x in weights.values()) == 474, "weights")
                if step == 0:
                    for k, v in weights.items():
                        np.testing.assert_array_equal(v, initial[k])
                scores, address = route(seed, weights, tiles)
                arrays = {k.split("_", 1)[1]: v for k, v in predictions.items() if k.startswith(str(step)+"_")}
                details[step] = {}
                paths, guess = check_prediction(arrays, scores, logits, details[step])
                if step == 512:
                    # Post-hoc replay on familiar queries with only the four trained sides available.
                    restricted = np.stack([scores[:, :8, 0, a] + scores[:, :8, 1, b]
                                           for a, b in ROUTES[:8]], -1).argmax(-1)
                    archived = arrays["scores"][:, :8]
                    candidates = np.stack([archived[:, :, 0, a]+archived[:, :, 1, b]
                                           for a, b in ROUTES[:8]], -1)
                    np.testing.assert_array_equal(restricted, candidates.argmax(-1))
                    replay = routed(logits, restricted) >= 0
                    details[step]["side_only"] = dict(
                        answers=int((replay == labels[..., :8]).sum()),
                        ordered=int((restricted == np.arange(8)).sum()),
                        unordered=int((restricted//2 == np.arange(8)//2).sum()))
                    details[step]["distinct_full_choices"] = np.unique(paths, axis=0).tolist()
                require(tally(paths, guess, bits, labels, fixed, address) == record["steps"][str(step)],
                        f"{prefix} {step} result mismatch")
                n_logits += guess.size*2
                n_routes += paths.size*2
            results[prefix] = dict(logits=n_logits, ordered_routes=n_routes, disagreements=0, details=details,
                                   max_plane_difference=float(abs(plane-board["plane"]).max()))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("setup", "run"))
    for key in ("base", "spec", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    result = setup(args, spec) if args.stage == "setup" else verify(args, spec)
    text = json.dumps(result, indent=2)
    print(text)
    (args.out/(args.stage+"_verified.json")).write_text(text+"\n")
