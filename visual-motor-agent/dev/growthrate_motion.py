"""Task 00430. Evaluate motion learning and inherited parameter displacement."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from command_motion import acquired
from command_reference import distance
from command_train import checked
from deepgrowth import extend, original, WIDTH
from deepgrowth_eval import vector
from deepgrowth_motion import TICKS
from folio_eval import archive
from growthrate_train import GROWTH, RATES, NEW
from movecheck import SOURCE
from priming_audit import require
from ratecontrol import manifest
import tencontest_eval as probes
import tencontest_open as audit
import tencontest_verify as verifier


def displacement(out, arm, initial):
    """Compute changes relative to each group's own initial norm."""
    values = {}
    old = original(torch.from_numpy(initial)).numpy()
    for t in (1, 16, 32, 500, 10000, 100000, 200000):
        w = vector(out/arm, t, 2*WIDTH)
        carried = original(torch.from_numpy(w)).numpy()
        if arm == "Frozen":
            np.testing.assert_array_equal(carried, old, strict=True)
        values[str(t)] = dict(carried=distance(old, carried), added=distance(initial[NEW], w[NEW]))
    return values


def comparable(rows, reference):
    """No more than a 10-point drop on each task immediately after learning."""
    scores = {}
    for kind, tick in (("food", "100000"), ("poison", "100000"), ("ball", "200000")):
        observed = rows[tick]["counts"][kind]
        target = reference[tick]["counts"][kind]
        n = target["n"]
        require(observed["n"] == n and n > 0, "Changed motion denominator")
        scores[kind] = 10*(target["hits"] - observed["hits"]) <= n
    return scores


@torch.inference_mode()
def run(out, parent, growth, vision):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Use the original evaluation card")
    files = manifest(growth, GROWTH)
    old = json.loads(checked(growth, files, "motion.json").read_text())
    prior = manifest(parent, SOURCE)
    initial = np.load(checked(growth, files, "Grown/weights/0.npy"), allow_pickle=False)
    taught = np.load(checked(parent, prior, "Ordinary/weights/100000.npy"), allow_pickle=False)
    np.testing.assert_array_equal(original(torch.from_numpy(initial)).numpy(), taught, strict=True)
    codec, net = probes.initial(vision, "cuda")
    cases = {w: probes.base.inputs(codec, w) for w in ("A", "Discs")}
    breakout = probes.court_inputs(codec)
    model = verifier.folio_check.initial(vision).cuda()
    inputs = verifier.encode(model)
    for predictor in (net, model.predictor):
        extend(predictor, "cuda").eval().requires_grad_(False)
    truth = probes.targets("right")[1]["correct"]
    target, last = audit.questions()
    copy = audit.score(audit.decode(last, target))
    require(copy == old["copy"], "Changed copy reference")
    (out/"motion").mkdir(exist_ok=True)
    arms = old["arms"]
    changes = {"Grown": old["displacement"]}
    for arm in RATES:
        rows = {}
        for tick in TICKS:
            path = out/"motion"/f"{arm}_{tick}.npz"
            weights = vector(out/arm, tick, 2*WIDTH)
            data = probes.forecast(codec, net, weights, cases, breakout)
            if tick == 0:
                np.testing.assert_array_equal(weights, initial, strict=True)
                verifier.compare(checked(growth, files, "motion/Grown_0.npz"), data)
            score = probes.store(path, data, truth)
            torch.nn.utils.vector_to_parameters(torch.from_numpy(weights).cuda(),
                                                model.predictor.parameters())
            verifier.compare(path, verifier.regenerate(model, inputs))
            _, images = audit.read(path)
            require(score == audit.score(audit.decode(images, target)), "Open pixel recount failed")
            rows[str(tick)] = score
            print(arm, tick, score["pct"], flush=True)
        ball = [rows[str(t)]["counts"]["ball"]["hits"] for t in TICKS[1:]]
        learned = acquired(copy["counts"]["ball"]["hits"], *ball, probes.TOTALS["ball"])
        arms[arm] = dict(scores=rows, ball_acquired=learned)
        changes[arm] = displacement(out, arm, initial)
    for row in arms.values():
        checks = comparable(row["scores"], arms["Grown"]["scores"])
        row.update(within_ten=checks, motion_pass=row["ball_acquired"] and all(checks.values()))
    archive(out/"motion.json", dict(number=415, copy=copy, arms=arms, displacement=changes), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent", "growth", "vision"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
