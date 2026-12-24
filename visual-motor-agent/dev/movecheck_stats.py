"""Task 00427. Independent CPU audit of the saved direction classifiers and controls."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import cursor_check as C
from cursor_check import array, require
from ratecontrol_check import manifest, verified


PARENT = "bd4d012bf9ba9e915d2ecad9d0616ba3d38f372825ebe3097d9f14e10bea0307"
LONG = (0, 6000, 100000, 100008, 100016, 100032, 100500, 110000, 200000, 300000,
        300500, 302000, 306000, 312000)
SCHEDULE = {a: LONG for a in ("Ordinary", "Slow", "Random", "Thirty")}
SCHEDULE["Fresh"] = (100000, 100008, 100016, 100032, 100500)
WIDTHS = dict(vision=1024, **{f"L{i}": 768 for i in range(1, 7)}, Norm=768, pixels=5)
TEST, FIT, SHUFFLES = 180, 228, 32


def labels(pairs):
    """Horizontal movement always takes precedence over a possible vertical move."""
    c, t = pairs.T
    require(np.all(c != t), "Overlapping movement pair")
    dx, dy = t % 6 - c % 6, t//6 - c//6
    return np.where(dx != 0, 2+(dx > 0), dy > 0).astype(np.uint8)


def boards(out, source):
    starts, legal = C.trials()
    C.check_layouts(starts)
    require(len(legal) == 672, "Wrong eligible set")
    rng = np.random.default_rng(42701)
    classes = labels(legal)
    chosen = np.concatenate([rng.permutation(np.flatnonzero(classes == i))[:57]
                             for i in range(4)])
    pairs = np.concatenate([starts[:TEST, :2], legal[chosen]]).astype(np.int16)
    truth = labels(pairs)
    require(len(np.unique(pairs, axis=0)) == TEST+FIT and
            np.array_equal(truth[TEST:], np.repeat(np.arange(4), 57)), "Fit/test overlap")
    with np.load(out/"boards.npz", allow_pickle=False) as saved:
        require(set(saved) == {"pairs", "labels"}, "Wrong input fields")
        np.testing.assert_array_equal(saved["pairs"], pairs, strict=True)
        np.testing.assert_array_equal(saved["labels"], truth, strict=True)
    with np.load(source("demos.npz"), allow_pickle=False) as demos:
        for key, size, seed in (("teach", 100000, 42202), ("return", 12000, 42203)):
            rows = array(demos[key], (size, 4), np.uint8, key)
            C.demonstration(rows, seed, starts, legal)
            if key == "teach":
                seen = set(map(tuple, rows[:, :2]))
                require(all(tuple(p) in seen for p in pairs[TEST:]), "Unexposed fit pair")
    return pairs, truth


def targets(y):
    """One correct head and 32 permuted controls share each design matrix."""
    rng = np.random.default_rng(42702)
    permutations = [np.arange(len(y))]+[rng.permutation(len(y)) for _ in range(SHUFFLES)]
    return np.eye(4)[y[np.stack(permutations, axis=1)]].reshape(len(y), -1)


def solve(train, y):
    """Use the primal system for narrow inputs and eigenvectors in sample space otherwise."""
    x = train.astype(np.float64)
    center = x.mean(axis=0)
    x -= center
    energy = np.einsum("ij,ij->", x, x)
    penalty = .001*energy if energy else 1.
    intercept = y.mean(axis=0)
    rhs = y-intercept
    if x.shape[1] <= len(x):
        w = np.linalg.solve(x.T@x+penalty*np.eye(x.shape[1]), x.T@rhs)
    else:
        value, axes = np.linalg.eigh(x@x.T)
        w = x.T@(axes@((axes.T@rhs)/(value[:, None]+penalty)))
    return np.vstack([w, intercept-center@w])


def predict(inputs, weights):
    output = inputs.astype(np.float64)@weights[:-1]+weights[-1]
    require(np.isfinite(output).all(), "Invalid probe scores")
    return output.reshape(len(inputs), -1, 4).argmax(-1).T.astype(np.uint8)


def metric(pairs, truth, pred):
    """Class recalls use all test rows, including native clicks and tied maxima."""
    require(pred.shape == truth.shape and np.isin(pred, np.arange(6)).all(), "Bad action")
    confusion = np.bincount(6*truth.astype(int)+pred, minlength=24).reshape(4, 6)
    cursor, goal = pairs.T
    movement = np.frombuffer(b"UDLRC?", "S1")[pred]
    closer = C.distance(C.move(cursor, movement), goal) < C.distance(cursor, goal)
    return dict(correct=int(np.trace(confusion)), closer=int(closer.sum()),
                balanced=float(100*np.mean(confusion.diagonal()/confusion.sum(1))),
                confusion=confusion.tolist())


def compare(actual, expected, key):
    if isinstance(expected, dict):
        require(set(actual) == set(expected), f"Wrong score fields in {key}")
        for k, value in expected.items():
            compare(actual[k], value, f"{key}/{k}")
    elif isinstance(expected, float):
        require(abs(actual-expected) < 1.e-10, f"Different {key}: {actual} vs {expected}")
    else:
        require(actual == expected, f"Different {key}")


def head(x, y, pairs, truth, weights, predictions, controls, locked):
    """The test rows never enter centering, penalty, fitting or label permutations."""
    n = len(truth)
    fitted = solve(x[n:], y)
    base = fitted[:, :4].copy()
    if locked is None:
        locked = base
    array(weights, base.shape, np.float64, "refit coefficients")
    require(np.isfinite(weights).all(), "Invalid coefficients")
    np.testing.assert_allclose(weights, base, atol=1.e-9, rtol=1.e-8)
    test = x[:n]
    raw = predict(test, fitted)
    old = predict(test, locked)[0]
    np.testing.assert_array_equal(predictions, np.stack([raw[0], old]), strict=True)
    np.testing.assert_array_equal(controls, raw[1:], strict=True)
    recalled = [(controls[:, truth == i] == i).mean(1) for i in range(4)]
    null = 25*np.sum(recalled, axis=0)
    return base, dict(refit=metric(pairs, truth, raw[0]), locked=metric(pairs, truth, old),
                      null_mean=float(null.mean()), null_max=float(null.max()))


def native(data, path, pairs):
    """Read the action from bytes, not from the saved feature vectors."""
    n = TEST+FIT
    lights = array(data["squares"], (n, 4, 5, 8, 8), np.uint8, "squares")
    sums = lights.sum((1, 3, 4), dtype=np.int32)
    expected = (sums/256).astype(np.float32)
    np.testing.assert_array_equal(data["pixels"], expected, strict=True)
    top = sums.max(1)
    decision = sums.argmax(1).astype(np.uint8)
    decision[(sums == top[:, None]).sum(1) != 1] = 5
    np.testing.assert_array_equal(data["native"], decision, strict=True)
    with np.load(path, allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw["starts"][:TEST, :2], pairs[:TEST], strict=True)
        np.testing.assert_array_equal(raw["squares"][:TEST, 0], lights[:TEST], strict=True)
        issued = np.frombuffer(b"UDLRC?", "S1")[decision[:TEST]]
        np.testing.assert_array_equal(raw["actions"][:TEST, 0], issued, strict=True)
        hits = int(np.count_nonzero(raw["hit"][:TEST, 0]))
    return decision[:TEST], hits


def decisions(rows):
    """A correct vertical move contributes five units, a horizontal one contributes one.
    There are 15 U, 15 D, 75 L and 75 R examples, so three units equal one point.
    """
    def units(tick, reader, stage="L6"):
        score = rows[str(tick)]["features"][stage][reader]
        cm = np.asarray(score["confusion"])
        require(cm.sum(axis=1).tolist() == [15, 15, 75, 75], "Different direction counts")
        return int(cm.diagonal() @ np.array([5, 5, 1, 1]))

    locked = units(300000, "locked")
    baseline = max(units(0, "refit"), units(300000, "refit", "vision"))
    current = units(300000, "refit")
    null = round(3*rows["300000"]["features"]["L6"]["null_max"])
    return dict(locked_useful=locked >= 240 and locked >= units(100000, "locked")-30
                and locked >= units(0, "locked")+30,
                refit_advantage=current >= baseline+30 and current > null)


def run(out, parent):
    files = manifest(parent, PARENT)
    def source(name):
        return verified(parent, files, name)

    pairs, truth = boards(out, source)
    y = targets(truth[TEST:])
    summary = json.loads((out/"summary.json").read_text())
    require(summary["number"] == 412 and set(summary["arms"]) == set(SCHEDULE), "Wrong study")
    expected = {f"{a}_{t}.npz" for a, ticks in SCHEDULE.items() for t in ticks}
    for folder in ("features", "probes"):
        require({p.name for p in (out/folder).glob("*.npz")} == expected,
                f"Unexpected {folder} schedule")
    keys = {k+"_"+name for name in WIDTHS for k in ("weights", "pred", "null")}
    gates = {}
    vision = initial = branch = None
    for arm, ticks in SCHEDULE.items():
        rows = summary["arms"][arm]
        require(set(rows) == set(map(str, ticks)), f"Wrong {arm} summary checks")
        frozen, computed = {}, {}
        for tick in (100000, *(t for t in ticks if t != 100000)):
            name = f"{arm}_{tick}.npz"
            with np.load(out/"features"/name, allow_pickle=False) as f:
                data = dict(f)
            with np.load(out/"probes"/name, allow_pickle=False) as f:
                probes = dict(f)
            require(set(data) == {*WIDTHS, "native", "squares"} and set(probes) == keys,
                    f"Unexpected fields in {name}")
            decision, hits = native(data, source(f"{arm}/forecasts/{tick}.npz"), pairs)
            row = dict(native=metric(pairs[:TEST], truth[:TEST], decision), hits=hits, features={})
            for feature, width in WIDTHS.items():
                x = array(data[feature], (TEST+FIT, width), np.float32, feature)
                require(np.isfinite(x).all(), f"Nonfinite {feature}")
                current, result = head(x, y, pairs[:TEST], truth[:TEST], probes["weights_"+feature],
                                       probes["pred_"+feature], probes["null_"+feature],
                                       frozen.get(feature))
                if tick == 100000:
                    frozen[feature] = current
                row["features"][feature] = result
            compare(rows[str(tick)], row, name)
            computed[str(tick)] = row
            if vision is None:
                vision = data["vision"]
            np.testing.assert_array_equal(data["vision"], vision, strict=True)
            fingerprint = {k: hashlib.sha256(np.ascontiguousarray(v)).digest()
                           for k, v in data.items()}
            if tick == 0:
                if initial is None:
                    initial = fingerprint
                require(initial == fingerprint, "Different P1 features")
            if tick == 100000 and arm == "Ordinary":
                branch = fingerprint
            if arm == "Fresh" and tick == 100000:
                require(branch == fingerprint, "Different switch point features")
            print(name, "matched native, clicks, nine refits, locked heads and shuffles", flush=True)


        if arm != "Fresh":
            gates[arm] = decisions(computed)
    compare(summary["decisions"], gates, "decisions")
    print("Verified all 61 frozen checks and 300k decisions", gates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
