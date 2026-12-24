"""Task 00428. Calibrate without labels, then score the unchanged vm-00412 L6 readers."""
import argparse
import json
from pathlib import Path

import numpy as np

from command_train import checked
from folio_eval import archive
from movecheck import TEST
from movecheck_fit import metric
from priming_audit import require
from ratecontrol import manifest
from recenter import FULL, PROBE, TAUGHT, TICKS, complement
from stream_live import save


def center(held, weights, reference, current):
    """Compute one translation for the whole batch. The original affine reader stays fixed."""
    w, b = weights[:-1], weights[-1]
    shift = reference - current
    offset = shift @ w
    fixed = held @ w + b
    scores = (held + shift) @ w + b
    require(np.isfinite(scores).all(), "Nonfinite centered predictions")
    pred = scores.argmax(1).astype(np.uint8)
    np.testing.assert_allclose(scores, fixed + offset, rtol=1.e-10, atol=1.e-10)
    require(np.array_equal(pred, (fixed + offset).argmax(1)), "Changed decision under projection")
    return dict(mean=current, shift=shift, offset=offset, scores=scores, pred=pred)


def calibrate(out, probe, refs):
    """Finish every calibration before any teacher labels or accuracy results are loaded."""
    with np.load(checked(probe, refs, "boards.npz"), allow_pickle=False) as original, \
            np.load(out/"calibration.npz", allow_pickle=False) as new:
        np.testing.assert_array_equal(new["pairs"], complement(original["pairs"]), strict=True)
    (out/"center").mkdir(exist_ok=True)
    for arm in FULL:
        path = checked(probe, refs, f"probes/{arm}_{TAUGHT}.npz")
        with np.load(path, allow_pickle=False) as reader:
            weights = reader["weights_L6"]
        require(weights.shape == (769, 4) and weights.dtype == np.float64, "Wrong reader")
        weights.setflags(write=False)
        for tick in TICKS:
            name = f"{arm}_{tick}.npz"
            with np.load(out/"features"/name, allow_pickle=False) as calibration:
                x = calibration["L6"]
            require(x.shape == (852, 768) and x.dtype == np.float32 and np.isfinite(x).all(),
                    "Wrong calibration features")
            mean = x.mean(axis=0, dtype=np.float64)
            if tick == TAUGHT:
                reference = mean.copy()
            with np.load(checked(probe, refs, "features/"+name), allow_pickle=False) as f:
                held = f["L6"][:TEST].astype(np.float64)
            require(held.shape == (TEST, 768), "Wrong held-out feature shape")
            results = center(held, weights, reference, mean)
            if tick == TAUGHT:
                require(not results["shift"].any(), "Nonzero correction at teaching")
            save(out/"center"/name, results)


def units(measure):
    """One Up or Down hit is 5/3 points and one Left or Right hit is 1/3 point."""
    table = np.asarray(measure["confusion"])
    require(table.sum(1).tolist() == [15, 15, 75, 75], "Unexpected test proportions")
    return int(table.diagonal() @ [5, 5, 1, 1])


def compare(pairs, truth, native, locked, centered, refit, hits):
    results = {k: metric(pairs, truth, p) for k, p in
               (("native", native), ("locked", locked), ("centered", centered), ("refit", refit))}
    fixed, calibrated, benchmark = (units(results[k]) for k in ("locked", "centered", "refit"))
    gain = calibrated >= fixed + 30
    before, after = locked == truth, centered == truth
    return dict(**results, hits=hits, gained=int((after & ~before).sum()), lost=int((before & ~after).sum()),
                material=gain, strong=gain and calibrated >= 240 and calibrated >= benchmark - 30)


def score(out, probe, refs):
    with np.load(checked(probe, refs, "boards.npz"), allow_pickle=False) as f:
        pairs, truth = f["pairs"][:TEST], f["labels"][:TEST]
    old = json.loads(checked(probe, refs, "summary.json").read_text())
    arms = {}
    for arm in FULL:
        rows = {}
        for tick in TICKS:
            name = f"{arm}_{tick}.npz"
            with np.load(checked(probe, refs, "features/"+name), allow_pickle=False) as f:
                native = f["native"][:TEST]
            with np.load(checked(probe, refs, "probes/"+name), allow_pickle=False) as f:
                refit, locked = f["pred_L6"]
            with np.load(out/"center"/name, allow_pickle=False) as new:
                pred = new["pred"]
            prior = old["arms"][arm][str(tick)]
            result = compare(pairs, truth, native, locked, pred, refit, prior["hits"])
            require(result["native"] == prior["native"] and all(
                result[k] == prior["features"]["L6"][k] for k in ("locked", "refit")),
                "Different vm-00412 benchmark")
            if tick == TAUGHT:
                np.testing.assert_array_equal(pred, locked, strict=True)
            rows[str(tick)] = result
            print(arm, tick, "fixed, centered, refitted, gains, losses",
                  *(result[k]["balanced"] for k in ("locked", "centered", "refit")),
                  result["gained"], result["lost"], flush=True)
        arms[arm] = rows
    archive(out/"summary.json", dict(number=413, arms=arms), False)


def run(out, probe):
    refs = manifest(probe, PROBE)
    calibrate(out, probe, refs)
    score(out, probe, refs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "probe"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
