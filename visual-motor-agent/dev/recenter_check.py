"""Task 00428. Audit calibration by taking differences in direction-score space."""
import argparse
import json
from pathlib import Path

import numpy as np

import cursor_check as C
from cursor_check import array, require
import movecheck_stats as M
from ratecontrol_check import manifest, verified

PROBE = "7fd930ba52a12421e92f2414ddb93a120ba5342222a92f28bd463a4371bc8b62"
ARMS = ("Ordinary", "Slow", "Random", "Thirty")
TICKS = (100000, 100032, 100500, 110000, 300000)


def layouts(excluded, calibration):
    starts, eligible = C.trials()
    classes = M.labels(eligible)
    rng = np.random.default_rng(42701)
    chosen = np.concatenate([rng.permutation(np.flatnonzero(classes == i))[:57] for i in range(4)])
    expected = np.vstack([starts[:180, :2], eligible[chosen]]).astype(np.int16)
    np.testing.assert_array_equal(excluded, expected, strict=True)
    allowed = ~np.eye(36, dtype=bool)
    allowed[tuple(expected.T)] = False
    require(allowed.sum() == 852, "Overlapping test and fit pairs")
    np.testing.assert_array_equal(calibration, np.argwhere(allowed).astype(np.int16), strict=True)
    return expected[:180]


def correction(taught, current, held, weights, saved, baseline=False):
    """Check both ways of applying the translation without any direction labels."""
    w, b = weights[:-1], weights[-1]
    x = held.astype(np.float64)
    delta = taught.astype(np.float64)-current
    shift = delta.mean(axis=0)
    offset = (delta@w).mean(axis=0)
    scores = x@w+b+offset
    pred = scores.argmax(1).astype(np.uint8)
    expected = dict(mean=current.mean(0, dtype=np.float64), shift=shift, offset=offset, scores=scores)
    require(set(saved) == {*expected, "pred"}, "Unexpected correction fields")
    for key, value in expected.items():
        actual = array(saved[key], value.shape, np.float64, key)
        require(np.isfinite(actual).all(), f"Invalid {key}")
        np.testing.assert_allclose(actual, value, atol=1.e-11, rtol=1.e-11, err_msg=key)
    if baseline:
        require(not saved["shift"].any() and not saved["offset"].any(), "Moved taught reader")
    for computed in (saved["scores"], (x+saved["shift"])@w+b, x@w+b+saved["offset"]):
        np.testing.assert_array_equal(computed.argmax(1), pred)
    np.testing.assert_array_equal(saved["pred"], pred, strict=True)
    return pred


def recount(pairs, truth, native, locked, centered, refit, hits):
    readers = dict(native=native, locked=locked, centered=centered, refit=refit)
    scores = {name: M.metric(pairs, truth, p) for name, p in readers.items()}
    require(np.bincount(truth).tolist() == [15, 15, 75, 75], "Wrong test classes")
    # Count in thirds of a percentage point to include exact boundaries.
    units = np.where(truth < 2, 5, 1)
    old, now, target = (p == truth for p in (locked, centered, refit))
    gain = int(units[now].sum())-int(units[old].sum())
    material = gain >= 30
    strong = material and int(units[now].sum()) >= max(240, int(units[target].sum())-30)
    return dict(**scores, hits=hits, gained=int((now & ~old).sum()), lost=int((old & ~now).sum()),
                material=material, strong=strong)


def run(out, probe):
    files = manifest(probe, PROBE)

    def source(name):
        return verified(probe, files, name)

    original = json.loads(source("capture.json").read_text())
    capture = json.loads((out/"capture.json").read_text())
    names = {f"{a}_{t}" for a in ARMS for t in TICKS}
    require(original["source"] == capture["source"] == M.PARENT and capture["probe"] == PROBE
            and original["vision"] == capture["vision"] and capture["predictors"] ==
            {k: original["predictors"][k] for k in names}, "Wrong checkpoint references")
    for folder in ("features", "center"):
        require({p.stem for p in (out/folder).glob("*.npz")} == names, f"Wrong {folder} schedule")
    with np.load(source("boards.npz")) as boards, np.load(out/"calibration.npz") as cal:
        require(set(cal) == {"pairs"}, "Unexpected calibration data")
        pairs = layouts(boards["pairs"], cal["pairs"])
        truth = M.labels(pairs)
        np.testing.assert_array_equal(boards["labels"][:180], truth, strict=True)

    prior = json.loads(source("summary.json").read_text())
    require(prior["number"] == 412, "Unexpected probe study")
    rows = {a: {} for a in ARMS}
    for arm in ARMS:
        with np.load(source(f"probes/{arm}_100000.npz")) as archive:
            w = array(archive["weights_L6"], (769, 4), np.float64, "taught head")
        for tick in TICKS:
            name = f"{arm}_{tick}.npz"
            with np.load(out/"features"/name) as f:
                require(set(f) == {"L6"}, "Unexpected calibration features")
                current = array(f["L6"], (852, 768), np.float32, "calibration")
            if tick == TICKS[0]:
                taught = current
            with np.load(source("features/"+name)) as f:
                x = array(f["L6"][:180], (180, 768), np.float32, "held features")
                light = f["squares"][:180].sum((1, 3, 4))
                native = light.argmax(1).astype(np.uint8)
                native[(light == light.max(1, keepdims=True)).sum(1) != 1] = 5
                np.testing.assert_array_equal(f["native"][:180], native, strict=True)
            with np.load(out/"center"/name) as saved:
                centered = correction(taught, current, x, w, saved, tick == TICKS[0])
            with np.load(source("probes/"+name)) as f:
                refit, locked = f["pred_L6"]
                np.testing.assert_array_equal(M.predict(x, w)[0], locked, strict=True)
                np.testing.assert_array_equal(M.predict(x, f["weights_L6"])[0], refit, strict=True)
            old = prior["arms"][arm][str(tick)]
            row = recount(pairs, truth, native, locked, centered, refit, old["hits"])
            M.compare(old["native"], row["native"], name)
            for key in ("locked", "refit"):
                M.compare(old["features"]["L6"][key], row[key], name+"/"+key)
            rows[arm][str(tick)] = row
            print(name, "matched calibration, translated scores, native actions and both probes")
    M.compare(json.loads((out/"summary.json").read_text()), dict(number=413, arms=rows), "summary")
    print("Verified all 20 checks including gains, losses and both decisions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "probe"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
