"""Task 00458. Compare each ordinary rollout with Twice and manual feedback."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from boardvision_scores import THRESHOLD
from cmdtexture import ARMS, SIGMAS, SAVES
import cmdtexture_scores as texture
from cursor_check import require
from flatstrip_scores import compare
from folio_eval import archive
from manyblocks_scores import read, validate_layouts
from twopass_scores import FILTER, quality, reference
import visionloop_scores as loop


def decide(current, twice, manual):
    """Strict improvement over Twice, with an independent check for matching manual retention."""
    conditions = {}
    matches = True
    for sigma in map(str, SIGMAS):
        row = current[sigma]["1000"]
        new = row["history"]["board"]
        old = twice[sigma]["1000"]["history"]["board"]
        filtered = manual[sigma]["1000"]["history"]["board"]
        gain = new["endpoint"]-old["endpoint"]
        conditions[sigma] = dict(gain=gain, improved=gain > 0,
                                 uninterrupted=new["uninterrupted"] > old["uninterrupted"],
                                 commands=row["history"]["strict_command"]["uninterrupted"] == row["clips"])
        matches &= all(new[k] >= filtered[k] for k in ("endpoint", "uninterrupted"))
    numerical = all(r["improved"] for r in conditions.values())
    useful = numerical and all(r["uninterrupted"] and r["commands"] for r in conditions.values())
    return dict(conditions=conditions, numerical=numerical, useful=useful, matches_filter=matches)


def condition(folder, samples, display, sigma, pool):
    """Score every snapshot and check its raw per-clip counts against the all-pass trace."""
    key = f"{display}_{sigma}"
    target = samples[display+"_0"]
    args = target, samples["starts"], samples["counts"], samples["actions"], display
    lit = np.full(len(target), display != "Off", bool)
    with np.load(folder/f"trace_{key}.npz", allow_pickle=False) as data:
        trace = dict(data)
    loop.validate(trace, lit)
    truth = loop.cohorts(trace, lit)
    rows = {"0": texture.score(samples[key], *args)}

    def snapshot(step):
        raw = read(folder/f"frames/{key}_{step}.npz")
        return texture.score(raw, *args, trace, truth, step)

    for step, row in zip(SAVES, pool.map(snapshot, SAVES), strict=True):
        rows[str(step)] = row
        print(folder.name, key, step, "correct", row["exact_clips"], "uninterrupted",
              row["history"]["board"]["uninterrupted"], "edge MAE", row["edge_mae"], flush=True)
    return rows, truth["board"]


def run(out, baseline, filtered, arm):
    from passdepth import BASELINE

    folder = out/arm
    with np.load(folder/"samples.npz", allow_pickle=False) as f:
        samples = dict(f)
    counts = samples["counts"]
    validate_layouts(samples["starts"], counts, samples["actions"])
    require(np.array_equal(counts, np.repeat(np.arange(11), 72)), "Unexpected count order")
    refs = dict(Control=reference(baseline, BASELINE, 442, samples),
                Filter=reference(filtered, FILTER, 441, samples))
    twice, manual = refs["Control"][0], refs["Filter"][0]
    pairs = {key: {name: {} for name in ARMS} for key in refs}
    rows, stable, first = {}, {}, {}
    with ThreadPoolExecutor(3) as pool:
        for display in ARMS:
            rows[display], stable[display], first[display] = {}, {}, {}
            for sigma in map(str, SIGMAS):
                saved, correct = condition(folder, samples, display, sigma, pool)
                rows[display][sigma] = saved
                first[display][sigma] = quality(saved["1"], twice[display][sigma]["1"])
                stable[display][sigma] = texture.stability(saved["1000"])
                for label, (reference_rows, accuracy) in refs.items():
                    old = reference_rows[display][sigma]["1000"]
                    pairs[label][display][sigma] = compare(correct, accuracy[display, sigma], counts,
                                                           saved["1000"], old)
    decisions = {d: decide(rows[d], twice[d], manual[d]) for d in ("Speckled", "Uniform")}
    archive(folder/"summary.json", dict(number=443, training_arm=arm, threshold=THRESHOLD, arms=rows,
                                        first_pass=first, paired=pairs, stability=stable, decision=decisions), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "baseline"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--filter", dest="filtered", type=Path, required=True)
    parser.add_argument("--arm", required=True, choices=("Noisy", "Ten"))
    run(**vars(parser.parse_args()))
