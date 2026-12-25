"""Task 00456. Compare raw reconstructions with ordinary feedback on the same clips."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

import boardvision_scores as vision
import cmdtexture_scores as texture
from cursor_check import array, require
from folio_eval import archive
from manyblocks_scores import read, validate_layouts
from ratecontrol_check import manifest, verified
import visionloop_scores as loop


CONTROL = "696ce9ad6e8389747822949f02b03733c9233bbc2bffcda2eca4417f3ba7b694"


def check_feed(raw, feed):
    """Require all five rounded means, independently per frame, and no other edits."""
    array(feed, raw.shape, np.uint8, "feedback images")
    expected = raw.copy()
    for x in range(8, 49, 10):
        patch = expected[:, :, 4:12, x:x+8]
        patch[:] = np.rint(patch.mean((2, 3), keepdims=True))
    require(np.array_equal(expected, feed), "Feedback differs from the five per-frame averages")


def score(raw, feed, target, starts, counts, assigned, arm, trace=None, truth=None, step=None):
    check_feed(raw, feed)
    result = texture.score(raw, target, starts, counts, assigned, arm, trace, truth, step)
    mean, std, change = texture.texture(feed, assigned)
    actions = np.full_like(assigned, b"?") if arm == "Off" else assigned
    stats = vision.commands(feed, feed-target.astype(np.int16), actions)

    def subset(mask):
        total = int(stats["lit"][mask].sum())*4*64
        mae = int(stats["command_error"][mask].sum())/total if total else None
        scores = {k: int(stats[k][mask].sum()) for k in
                  ("command_correct", "false_positive", "lit_below_threshold", "lit_ties")}
        return dict(**scores, command_mae=mae, square_mean=float(mean[mask].mean()),
                    square_std=float(std[mask].mean()), square_change=float(change[mask].mean()))

    result["feed"] = subset(np.ones(len(counts), bool))
    for k, row in result["by_count"].items():
        row["feed"] = subset(counts == int(k))
    return result


def compare(boards, ordinary, counts, row, reference):
    """Positive gains and paired wins favor the changed feedback path."""
    for trace, saved in ((boards, row), (ordinary, reference)):
        require(loop.history(trace) == saved["history"]["board"], "Inconsistent board history")
    return texture.paired(boards, ordinary, counts)


def run(out, control):
    from cmdtexture import ARMS, SIGMAS, SAVES

    files = manifest(control, CONTROL)
    ordinary = json.loads(verified(control, files, "summary.json").read_text())
    require(ordinary["number"] == 440 and ordinary["threshold"] == vision.THRESHOLD,
            "Unexpected control study")
    with np.load(verified(control, files, "samples.npz"), allow_pickle=False) as original:
        with np.load(out/"samples.npz", allow_pickle=False) as f:
            require(set(f.files) == set(original.files), "Unexpected input keys")
            data = dict(f)
        for k, value in data.items():
            np.testing.assert_array_equal(value, original[k], strict=True)
    starts, counts, assigned = (data[k] for k in ("starts", "counts", "actions"))
    validate_layouts(starts, counts, assigned)
    require(np.array_equal(counts, np.repeat(np.arange(11), 72)), "Unexpected groups")
    arms, pairs, stable = {}, {}, {}
    with ThreadPoolExecutor(3) as pool:
        for arm in ARMS:
            arms[arm], pairs[arm], stable[arm] = {}, {}, {}
            lit = np.full(len(counts), arm != "Off", bool)
            target = data[arm+"_0"]
            for sigma in map(str, SIGMAS):
                key = f"{arm}_{sigma}"
                rows = arms[arm][sigma] = {}
                rows["0"] = texture.score(data[key], target, starts, counts, assigned, arm)
                with np.load(out/f"trace_{key}.npz", allow_pickle=False) as f:
                    trace = dict(f)
                loop.validate(trace, lit)
                truth = loop.cohorts(trace, lit)
                with np.load(verified(control, files, f"trace_{key}.npz"), allow_pickle=False) as f:
                    baseline = f["exact_frames"] == 4
                first = read(verified(control, files, f"frames/{key}_1.npz"))

                def snapshot(step):
                    raw = read(out/f"frames/{key}_{step}.npz")
                    if step == 1:
                        np.testing.assert_array_equal(raw, first, strict=True)
                    feed = read(out/f"feed/{key}_{step}.npz")
                    return score(raw, feed, target, starts, counts, assigned, arm, trace, truth, step)

                for step, row in zip(SAVES, pool.map(snapshot, SAVES), strict=True):
                    rows[str(step)] = row
                    print(key, step, "correct", row["exact_clips"], "uninterrupted",
                          row["history"]["board"]["uninterrupted"], "square mean", row["square_mean"],
                          "after averaging", row["feed"]["square_mean"], flush=True)
                pairs[arm][sigma] = compare(truth["board"], baseline, counts, rows["1000"],
                                            ordinary["arms"][arm][sigma]["1000"])
                stable[arm][sigma] = texture.stability(rows["1000"])
    checks = {a: texture.decision(arms[a], ordinary["arms"][a]) for a in ("Speckled", "Uniform")}
    archive(out/"summary.json", dict(number=441, threshold=vision.THRESHOLD, arms=arms,
                                     paired=pairs, stability=stable, decision=checks), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "control"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(**vars(parser.parse_args()))
