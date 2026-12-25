"""Task 00457. Compare the two-pass learner to ordinary and flattened feedback."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from boardvision_scores import THRESHOLD
from cmdtexture import ARMS, SIGMAS, SAVES
import cmdtexture_scores as texture
from cursor_check import array, require
from flatstrip_scores import CONTROL, compare as paired
from folio_eval import archive
from manyblocks_scores import read, validate_layouts
from ratecontrol_check import manifest, verified
import visionloop_scores as loop


FILTER = "356a351070f19c3d016e2feda2bdce73f1596554208ec522c80194b09b031e5b"


def quality(first, baseline):
    """Report target errors on the first reconstruction. Positive differences mean larger errors."""
    row = {k: first[k] for k in ("clips", "exact_clips", "command_correct", "false_positive")}
    for name in ("board", "edge", "pixel"):
        row[name+"_delta"] = first[name+"_mae"]-baseline[name+"_mae"]
    return row


def decide(current, ordinary, filtered):
    """The improvement test and the manual filter comparison are separate criteria."""
    result = texture.decision(current, ordinary)
    result["matches_filter"] = all(
        current[s]["1000"]["history"]["board"][metric] >= filtered[s]["1000"]["history"]["board"][metric]
        for s in ("0", "25") for metric in ("endpoint", "uninterrupted"))
    return result


def reference(folder, digest, experiment, samples):
    files = manifest(folder, digest)
    summary = json.loads(verified(folder, files, "summary.json").read_text())
    require(summary["number"] == experiment and summary["threshold"] == THRESHOLD, "Wrong comparison")
    with np.load(verified(folder, files, "samples.npz"), allow_pickle=False) as old:
        require(set(old.files) == set(samples), "Unexpected inputs")
        for k, value in samples.items():
            np.testing.assert_array_equal(value, old[k], strict=True)
    accuracy = {}
    for arm in ARMS:
        for sigma in SIGMAS:
            path = verified(folder, files, f"trace_{arm}_{sigma}.npz")
            exact = array(read(path, "exact_frames"), (1000, 792), np.uint8, "baseline frames")
            accuracy[arm, str(sigma)] = exact == 4
    return summary["arms"], accuracy


def run(out, control, filtered):
    with np.load(out/"samples.npz", allow_pickle=False) as f:
        samples = dict(f)
    starts, counts, assigned = (samples[k] for k in ("starts", "counts", "actions"))
    validate_layouts(starts, counts, assigned)
    require(np.array_equal(counts, np.repeat(np.arange(11), 72)), "Unexpected count order")
    references = dict(Control=reference(control, CONTROL, 440, samples),
                      Filter=reference(filtered, FILTER, 441, samples))
    ordinary, manual = references["Control"][0], references["Filter"][0]
    pairs = {k: {arm: {} for arm in ARMS} for k in references}
    arms, stable, first = {}, {}, {}
    with ThreadPoolExecutor(3) as pool:
        for arm in ARMS:
            arms[arm], stable[arm], first[arm] = {}, {}, {}
            target = samples[arm+"_0"]
            lit = np.full(len(counts), arm != "Off", bool)
            for sigma in map(str, SIGMAS):
                key = f"{arm}_{sigma}"
                rows = arms[arm][sigma] = {}
                rows["0"] = texture.score(samples[key], target, starts, counts, assigned, arm)
                with np.load(out/f"trace_{key}.npz", allow_pickle=False) as data:
                    trace = dict(data)
                loop.validate(trace, lit)
                truth = loop.cohorts(trace, lit)

                def snapshot(step):
                    raw = read(out/f"frames/{key}_{step}.npz")
                    return texture.score(raw, target, starts, counts, assigned, arm, trace, truth, step)

                for step, row in zip(SAVES, pool.map(snapshot, SAVES), strict=True):
                    rows[str(step)] = row
                    print(key, step, "correct", row["exact_clips"], "uninterrupted",
                          row["history"]["board"]["uninterrupted"], "edge MAE", row["edge_mae"], flush=True)
                for name, (baseline, accuracy) in references.items():
                    pairs[name][arm][sigma] = paired(truth["board"], accuracy[arm, sigma], counts,
                                                     rows["1000"], baseline[arm][sigma]["1000"])
                first[arm][sigma] = quality(rows["1"], ordinary[arm][sigma]["1"])
                stable[arm][sigma] = texture.stability(rows["1000"])
    decisions = {a: decide(arms[a], ordinary[a], manual[a]) for a in ("Speckled", "Uniform")}
    archive(out/"summary.json", dict(number=442, threshold=THRESHOLD, arms=arms, first_pass=first,
                                     paired=pairs, stability=stable, decision=decisions), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--filter", dest="filtered", type=Path, required=True)
    run(**vars(parser.parse_args()))
