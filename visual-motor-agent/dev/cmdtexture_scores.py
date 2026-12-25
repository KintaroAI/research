"""Task 00455. Score matched board feedback and texture inside the assigned square."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from boardvision_scores import COMMANDS, THRESHOLD
from cursor_check import array, require
from folio_eval import archive
import manyblocks_scores as boards
import visionloop_scores as loop


def texture(frames, assigned):
    """Sample the intended square even with no light or a brighter distractor."""
    indices = assigned[:, None] == COMMANDS
    require(indices.any(1).all(), "Missing assigned square")
    left = 8+10*indices.argmax(1)
    x = left[:, None, None, None]+np.arange(8)
    patch = np.take_along_axis(frames[:, :, 4:12], x, axis=3).astype(np.int16)
    # Compute spatial spread before averaging so a uniform flickering patch has zero texture.
    return (patch.mean((1, 2, 3)), patch.std((2, 3)).mean(1),
            np.abs(np.diff(patch, axis=1)).mean((1, 2, 3)))


def score(frames, target, starts, counts, assigned, arm, trace=None, truth=None, step=None):
    actions = np.full_like(assigned, b"?") if arm == "Off" else assigned
    result = boards.score(frames, target, starts, counts, actions, trace, truth, step)
    mean, std, change = texture(frames, assigned)

    def add(row, mask):
        row.update(square_mean=float(mean[mask].mean()), square_std=float(std[mask].mean()),
                   square_change=float(change[mask].mean()))
        if trace is not None:
            correct = truth["command"][:step, mask] & ~trace["lit_below_threshold"][:step, mask]
            row["history"]["strict_command"] = loop.history(correct)

    add(result, np.ones(len(counts), bool))
    for k, row in result["by_count"].items():
        add(row, counts == int(k))
    return result


def paired(uniform, speckled, counts):
    """Wins mean correct with Uniform alone, losses mean correct with Speckled alone."""
    require(uniform.shape == speckled.shape and uniform.shape[1] == len(counts), "Unpaired traces")

    def compare(u, s):
        return dict(both=int((u & s).sum()), win=int((u & ~s).sum()),
                    loss=int((~u & s).sum()), neither=int((~u & ~s).sum()))

    def subset(take):
        return dict(endpoint=compare(uniform[-1, take], speckled[-1, take]),
                    uninterrupted=compare(uniform[:, take].all(0), speckled[:, take].all(0)))

    result = subset(np.ones(len(counts), bool))
    result["by_count"] = {str(k): subset(counts == k) for k in np.unique(counts)}
    return result


def stability(row):
    """Retain at least 99% of initially correct boards and commands, ≤1% false lights."""
    checks = boards.stability(row)
    if row["lit"] == 0:
        checks["commands"] = True
        checks["stable"] = checks["boards"] and checks["unlit"]
    return checks


def decision(uniform, speckled):
    """Both noise settings must improve at the endpoint without losing continuous successes."""
    conditions = {}
    for sigma in ("0", "25"):
        a, b = uniform[sigma]["1000"], speckled[sigma]["1000"]
        gain = a["exact_clips"]-b["exact_clips"]
        continuous = a["history"]["board"]["uninterrupted"] >= b["history"]["board"]["uninterrupted"]
        strict = a["history"]["strict_command"]["uninterrupted"] == a["clips"]
        conditions[sigma] = dict(gain=gain, improved=100*gain >= 5*a["clips"],
                                 uninterrupted=continuous, commands=strict)
    useful = all(c["improved"] and c["uninterrupted"] and c["commands"] for c in conditions.values())
    return dict(useful=useful, conditions=conditions)


def run(out):
    from cmdtexture import ARMS, SIGMAS, SAVES

    n = 792
    with np.load(out/"samples.npz", allow_pickle=False) as data:
        starts, counts, assigned = data["starts"], data["counts"], data["actions"]
        boards.validate_layouts(starts, counts, assigned)
        require(np.array_equal(counts, np.repeat(np.arange(11), 72)), "Unexpected obstacle counts")
        inputs = {(arm, sigma): array(data[f"{arm}_{sigma}"], (n, 4, 64, 64), np.uint8, "input")
                  for arm in ARMS for sigma in SIGMAS}

    arms, accuracy, stable = {}, {}, {}
    with ThreadPoolExecutor(3) as pool:
        for arm in ARMS:
            arms[arm], accuracy[arm], stable[arm] = {}, {}, {}
            target = inputs[arm, 0]
            lit = np.full(n, arm != "Off", bool)
            for sigma in SIGMAS:
                with np.load(out/f"trace_{arm}_{sigma}.npz", allow_pickle=False) as f:
                    trace = dict(f)
                loop.validate(trace, lit)
                truth = loop.cohorts(trace, lit)
                accuracy[arm][sigma] = truth["board"]
                rows = arms[arm][str(sigma)] = {}
                rows["0"] = score(inputs[arm, sigma], target, starts, counts, assigned, arm)

                def snapshot(step):
                    frames = boards.read(out/f"frames/{arm}_{sigma}_{step}.npz")
                    return score(frames, target, starts, counts, assigned, arm, trace, truth, step)

                for step, row in zip(SAVES, pool.map(snapshot, SAVES), strict=True):
                    rows[str(step)] = row
                    print(arm, sigma, step, "exact", row["exact_clips"], "uninterrupted",
                          row["history"]["board"]["uninterrupted"], "square std", row["square_std"], flush=True)
                stable[arm][str(sigma)] = stability(rows["1000"])
    pairs = {str(s): paired(accuracy["Uniform"][s], accuracy["Speckled"][s], counts) for s in SIGMAS}
    checks = decision(arms["Uniform"], arms["Speckled"])
    archive(out/"summary.json", dict(number=440, threshold=THRESHOLD, arms=arms, paired=pairs,
                                     stability=stable, decision=checks), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
