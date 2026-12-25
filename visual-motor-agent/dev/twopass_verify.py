"""Task 00457. Audit two-pass training and raw feedback against both archived controls."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import boardvision_verify as vision_audit
import cmdtexture_verify as probe
import cursor_check
from cursor_check import array, require
import flatstrip_verify as previous
import manyblocks_verify as boards
from ratecontrol_check import exact, manifest, verified
import shared_vision
import visionloop_verify as loop

FILTER = "356a351070f19c3d016e2feda2bdce73f1596554208ec522c80194b09b031e5b"
END = boards.TICKS[-1]
LABELS = ("empty", "cursor", "goal", "both", "block", "tie")


def losses(terms, combined, initial):
    array(terms, (len(combined), 2), np.float32, "loss terms")
    require(np.isfinite(terms).all() and (terms >= 0).all(), "Invalid loss term")
    exact(combined, terms.mean(axis=1), "mean training loss")
    require(terms[0, 0] == initial, "Initial loss differs from vm439")


@torch.inference_mode()
def first_terms(model, frames, clean):
    """Recompute both costs on CPU using real byte feedback and differences of signed errors."""
    target = torch.as_tensor(clean).double()/255
    images = torch.as_tensor(frames)
    values = []
    for _ in range(2):
        prediction = model.paint(model.codes(images))
        residual = prediction.double()-target
        brightness = (residual.square()*(1+8*target)).mean()
        edges = sum(torch.diff(residual, dim=d).square().mean() for d in (-1, -2))/2
        values.append(float(brightness+edges))
        images = (prediction*255).round().clamp(0, 255).byte()
    return np.array(values)


def training(out, parent, files, model):
    for key in ("schedule.npz", "audit.npz"):
        verified(parent, files, key)
        verified(out, files, key)
    boards.schedule(out, cursor_check.trials()[0][:180, :2])
    old = json.loads(verified(parent, files, "training.json").read_text())
    info = json.loads((out/"training.json").read_text())
    require(old["arms"] == ["Once"] and info == dict(old, arms=["Twice"]), "Different training settings")
    folder = out/"Twice"
    initial = np.load(verified(parent, files, "Once/losses.npy"), allow_pickle=False)[0]
    terms = np.load(folder/"terms.npy", allow_pickle=False)
    combined = np.load(folder/"losses.npy", allow_pickle=False)
    array(combined, (END,), np.float32, "training loss")
    losses(terms, combined, initial)
    with np.load(out/"audit.npz", allow_pickle=False) as f:
        expected = first_terms(model, f["inputs"][0], f["target"][0])
    # CPU and GPU convolutions can disagree on which side of a quantization boundary
    # an output falls. The initial GPU term must still match the original GPU run exactly.
    np.testing.assert_allclose(terms[0], expected, rtol=0, atol=.0002)
    for tick in boards.TICKS:
        vision_audit.weights(folder, "Twice", tick, model)
    boards.check_optimizer(folder, model)
    print("Matched vm439 schedule and audit files byte for byte, first GPU loss, all", END,
          "loss means, checkpoints and optimizer. First batch CPU absolute errors",
          np.abs(expected-terms[0]), flush=True)


def check_failures(records, frames, good, data):
    """Independently identify changed tiles, including mixed frame labels and transient errors."""
    labels = boards.classify(vision_audit.cells(frames))
    truth = boards.classify(vision_audit.cells(data["target"][:, :1]))
    changed = labels != truth
    require(np.array_equal(~changed.any((1, 2)), good[-1]), "Final board disagreement")
    expected = []
    for i in np.flatnonzero(~good.all(0)):
        c, g, *obstacles = data["starts"][i].tolist()
        changes = [dict(cell=int(j), original=LABELS[truth[i, 0, j]],
                        final=[LABELS[v] for v in labels[i, :, j]]) for j in np.flatnonzero(changed[i].any(0))]
        failed = np.flatnonzero(~good[:, i])
        expected.append(dict(layout=int(i % 72)+1, cursor=c, target=g, obstacles=[b for b in obstacles if b >= 0],
                             command=data["actions"][i].decode(), first=int(failed[0])+1,
                             passes_wrong=len(failed), final_changes=changes))
    require(records == expected, "Failure breakdown differs")


def check_transitions(raw, last_raw, tick, last, t, model, checks, source):
    """For pass two, the input must equal the unaltered first reconstruction."""
    if tick <= 2:
        loop.transition(raw, last_raw, None if tick == 1 else source, t["change"][tick-1],
                        t["board_change"][tick-1], t["two_cycle"][tick-1])
        checks.append(probe.replay(model, last_raw, raw))
    else:
        repeat = (t["change"][last-1] == 0) | (t["two_cycle"][last-1] & ((tick-last) % 2 == 0))
        require(np.array_equal(last_raw[repeat], raw[repeat]), "Inconsistent recurrence")


def first_pass(row, reference):
    return dict(clips=row["clips"], exact_clips=row["exact_clips"], command_correct=row["command_correct"],
                false_positive=row["false_positive"],
                **{k+"_delta": row[k+"_mae"]-reference[k+"_mae"] for k in ("board", "edge", "pixel")})


def run_arm(out, references, samples, arm, sigma, model, summary, failures, checks):
    codes = samples["actions"]
    actions = np.full_like(codes, b"?") if arm == "Off" else codes
    data = dict(starts=samples["starts"], counts=samples["counts"], target=samples[arm+"_0"], actions=actions)
    name = f"{arm}_{sigma}"
    source = samples[name]
    rows = summary["arms"][arm][sigma]
    probe.scores(data, source, rows["0"], codes)
    t = previous.trace(out/f"trace_{name}.npz", data, source)
    lit = actions != b"?"
    good = loop.cohorts(t, lit)
    loop.compare(summary["stability"][arm][sigma], probe.stability(good, lit), "stability")
    last_raw, last = source, 0
    for tick in probe.SAVES:
        raw = previous.read(out/f"frames/{name}_{tick}.npz")
        probe.scores(data, raw, rows[str(tick)], codes, t, good, tick)
        check_transitions(raw, last_raw, tick, last, t, model, checks, source)
        last_raw, last = raw, tick
    check_failures(failures[name], last_raw, good["board"], data)
    strict = good["command"] & ~t["lit_below_threshold"]
    decisions = {}
    for label, (folder, files) in references.items():
        archived = previous.trace(verified(folder, files, f"trace_{name}.npz"), data, source)
        if label == "Control":
            original = previous.read(verified(folder, files, f"frames/{name}_1.npz"))
            values = boards.readout(original, data)
            row = boards.aggregate(values, np.ones(len(source), bool))
            loop.compare(summary["first_pass"][arm][sigma], first_pass(rows["1"], row), "first-pass change")
        comparison = summary["paired"][label][arm][sigma]
        decisions[label] = previous.paired(good["board"], archived["exact_frames"] == 4,
                                           data, comparison, strict)
    print(arm, sigma, "verified raw feedback, histories, texture, failures and both paired contrasts.", flush=True)
    return decisions


def verify(out, parent, control, filtered, vision):
    files = manifest(parent, probe.PARENT)
    references = dict(Control=(control, manifest(control, previous.CONTROL)),
                      Filter=(filtered, manifest(filtered, FILTER)))
    for root, hashes in references.values():
        verified(root, hashes, "samples.npz")
        verified(out, hashes, "samples.npz")
    samples = probe.probes(out, parent, files)
    model = shared_vision.load("cpu", folder=vision)
    training(out, parent, files, model)
    require(not model.training and not any(p.requires_grad for p in model.parameters()), "Weights unfrozen")
    require(not (out/"feed").exists(), "Unexpected processed feedback")
    summary = json.loads((out/"summary.json").read_text())
    failures = json.loads((out/"failures.json").read_text())
    loop.compare(summary, dict(number=442, threshold=114.375), "metadata")
    checks = []
    for arm in probe.ARMS:
        decisions = {str(s): run_arm(out, references, samples, arm, str(s), model, summary, failures, checks)
                     for s in probe.SIGMAS}
        if arm != "Off":
            check_decisions(summary["decision"][arm], decisions)
    print("Replayed", 22*len(checks), "one-step CPU samples. Worst pixel and batch MAE",
          *np.max(checks, axis=0), flush=True)


def check_decisions(row, conditions):
    useful, matches = True, True
    for sigma, tests in conditions.items():
        control = tests["Control"]
        loop.compare(row["conditions"][sigma], control, "gain against ordinary feedback")
        useful &= control["improved"] and control["commands"] and control["uninterrupted"]
        matches &= tests["Filter"]["gain"] >= 0 and tests["Filter"]["uninterrupted"]
    loop.compare(row, dict(useful=useful, matches_filter=matches), "training decision")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "parent", "vision", "control"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--filter", dest="filtered", type=Path, required=True)
    verify(**vars(parser.parse_args()))
