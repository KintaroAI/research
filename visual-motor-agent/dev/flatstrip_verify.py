"""Task 00456. Audit raw and feedback images independently against ordinary feedback."""
import argparse
import json
from pathlib import Path

import numpy as np

import boardvision_verify as vision
import cmdtexture_verify as control_audit
from cursor_check import array, require
import manyblocks_verify as boards
import printed_train
from ratecontrol_check import exact, manifest, verified
import visionloop_verify as loop

CONTROL = "696ce9ad6e8389747822949f02b03733c9233bbc2bffcda2eca4417f3ba7b694"
ARMS = control_audit.ARMS
SIGMAS = control_audit.SIGMAS
SAVES = control_audit.SAVES


def flattened(raw):
    """Integer round-to-nearest with even ties, separately for each 64-pixel square."""
    result = raw.copy()
    for x in range(8, 49, 10):
        sums = raw[..., 4:12, x:x+8].sum((-2, -1), dtype=np.int32)
        q, rem = np.divmod(sums, 64)
        up = (rem > 32) | ((rem == 32) & (q % 2 == 1))
        result[..., 4:12, x:x+8] = (q+up)[..., None, None]
    return result


def feed_scores(raw, feed, data, codes, row):
    exact(feed, flattened(raw), "per-frame feedback")
    measures = control_audit.texture(feed, codes)
    values = boards.commands(data["actions"], feed, data["target"])
    for group, take in boards.subsets(row, data):
        expected = {k: int(values[k][take].sum()) for k in
                    ("command_correct", "false_positive", "lit_below_threshold", "lit_ties")}
        denominator = int(values["lit"][take].sum())*256
        error = int(values["command_error"][take].sum())
        expected["command_mae"] = error/denominator if denominator else None
        loop.compare(group["feed"], expected, "feedback commands")
        for k, v in measures.items():
            require(abs(group["feed"][k]-v[take].mean()) < 1e-12, f"Incorrect feed {k}")


def paired(new, old, samples, row, strict):
    """Read matched outcomes directly from both trajectories, keeping their layout order."""
    for result, take in boards.subsets(row, samples):
        for name, a, b in (("endpoint", new[-1], old[-1]),
                           ("uninterrupted", new.all(0), old.all(0))):
            loop.compare(result[name], control_audit.paired(a[take], b[take]), "paired "+name)
    gain = int(new[-1].sum())-int(old[-1].sum())
    return dict(gain=gain, improved=gain >= 40,
                uninterrupted=bool(new.all(0).sum() >= old.all(0).sum()), commands=bool(strict.all()))


def read(path):
    with np.load(path, allow_pickle=False) as f:
        require(f.files == ["frames"], "Invalid frame file")
        return array(f["frames"], control_audit.SHAPE, np.uint8, "snapshot")


def trace(path, data, initial):
    with np.load(path, allow_pickle=False) as f:
        t = dict(f)
    require(t["exact_frames"].shape == (1000, len(initial)), "Wrong trace length")
    loop.check_trace(t, data["target"], initial, data["actions"] != b"?")
    return t


def check_step(raw, previous, earlier, model, model_input, t, tick):
    """Transitions use the preceding raw prediction. The encoder uses the flattened input."""
    loop.transition(raw, previous, earlier, t["change"][tick-1], t["board_change"][tick-1],
                    t["two_cycle"][tick-1])
    return control_audit.replay(model, model_input, raw)


def run_arm(out, control, files, samples, arm, sigma, model, summary, checks):
    codes = samples["actions"]
    actions = np.full_like(codes, b"?") if arm == "Off" else codes
    data = dict(starts=samples["starts"], counts=samples["counts"], actions=actions,
                target=samples[arm+"_0"])
    source = samples[f"{arm}_{sigma}"]
    rows = summary["arms"][arm][str(sigma)]
    control_audit.scores(data, source, rows["0"], codes)
    name = f"trace_{arm}_{sigma}.npz"
    old = trace(verified(control, files, name), data, source)
    t = trace(out/name, data, source)
    for key in t:
        exact(t[key][0], old[key][0], "first-pass trace "+key)
    lit = actions != b"?"
    good = loop.cohorts(t, lit)
    loop.compare(summary["stability"][arm][str(sigma)], control_audit.stability(good, lit), "stability")
    previous = model_input = source
    last = 0
    for tick in SAVES:
        name = f"{arm}_{sigma}_{tick}.npz"
        raw, feed = read(out/"frames"/name), read(out/"feed"/name)
        if tick == 1:
            exact(raw, read(verified(control, files, "frames/"+name)), "archived first pass")
        row = rows[str(tick)]
        control_audit.scores(data, raw, row, codes, t, good, tick)
        feed_scores(raw, feed, data, codes, row)
        if tick <= 2:
            checks.append(check_step(raw, previous, None if tick == 1 else source, model, model_input, t, tick))
        else:
            repeated = (t["change"][last-1] == 0) | (t["two_cycle"][last-1] & ((tick-last) % 2 == 0))
            require(np.array_equal(previous[repeated], raw[repeated]), "Inconsistent raw recurrence")
        previous, model_input, last = raw, feed, tick
    print(arm, sigma, "matched vm440 pass one and all raw and flattened snapshot checks.", flush=True)
    strict = good["command"] & ~t["lit_below_threshold"]
    return paired(good["board"], old["exact_frames"] == 4, data, summary["paired"][arm][str(sigma)], strict)


def verify(out, control, parent):
    files = manifest(control, CONTROL)
    source = manifest(parent, control_audit.PARENT)
    verified(parent, source, "Once/vision_40000.pt")
    samples = control_audit.probes(out, parent, source)
    with np.load(verified(control, files, "samples.npz"), allow_pickle=False) as f:
        require(set(samples) == set(f.files), "Unmatched ordinary inputs")
        for key, value in samples.items():
            exact(f[key], value, "ordinary control "+key)
    summary = json.loads((out/"summary.json").read_text())
    loop.compare(summary, dict(number=441, threshold=114.375), "experiment")
    model = printed_train.vision("cpu").eval().requires_grad_(False)
    vision.weights(parent/"Once", "Once", 40000, model)
    checks = []
    for arm in ARMS:
        passed = True
        for sigma in SIGMAS:
            conditions = run_arm(out, control, files, samples, arm, sigma, model, summary, checks)
            if arm != "Off":
                loop.compare(summary["decision"][arm]["conditions"][str(sigma)], conditions, "criteria")
                passed &= all(conditions[k] for k in ("improved", "uninterrupted", "commands"))
        if arm != "Off":
            require(summary["decision"][arm]["useful"] == passed, f"Incorrect decision for {arm}")
    print("CPU replayed", len(checks)*22, "one-step samples. Worst pixel and batch MAE",
          *np.max(checks, axis=0), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "control", "parent"):
        parser.add_argument("--"+name, type=Path, required=True)
    verify(**vars(parser.parse_args()))
