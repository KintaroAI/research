"""Task 00429. Check open motion acquisition at both switches for each predictor."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from command_motion import acquired
from command_reference import distance
from command_train import checked
from deepgrowth import extend, original, PREFIX, WIDTH
from deepgrowth_eval import vector
from folio_eval import archive
from movecheck import SOURCE
from priming_audit import require
from ratecontrol import manifest
import tencontest_eval as probes
import tencontest_open as audit
import tencontest_verify as verifier

TICKS = (0, 100000, 200000)


def displacement(out, parent, files):
    """Descriptive check of which weights moved. No alternate model is run."""
    old = np.load(checked(parent, files, "Ordinary/weights/100000.npy"), allow_pickle=False)
    start = vector(out/"Grown", 0, 2*WIDTH)
    np.testing.assert_array_equal(original(torch.from_numpy(start)).numpy(), old, strict=True)
    fresh = slice(PREFIX, PREFIX+WIDTH)
    values = {}
    for t in (1, 16, 32, 500, 10000, 100000, 200000):
        base = np.load(checked(parent, files, f"Ordinary/weights/{100000+t}.npy"), allow_pickle=False)
        grown = vector(out/"Grown", t, 2*WIDTH)
        carried = original(torch.from_numpy(grown)).numpy()
        values[str(t)] = dict(base=distance(old, base), carried=distance(old, carried),
                              added=distance(start[fresh], grown[fresh]))
    return values


@torch.inference_mode()
def run(out, parent, vision):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Use the original evaluation card")
    files = manifest(parent, SOURCE)
    old = json.loads(checked(parent, files, "motion.json").read_text())
    codec, net = probes.initial(vision, "cuda")
    cases = {w: probes.base.inputs(codec, w) for w in ("A", "Discs")}
    breakout = probes.court_inputs(codec)
    model = verifier.folio_check.initial(vision).cuda()
    inputs = verifier.encode(model)
    truth = probes.targets("right")[1]["correct"]
    target, last = audit.questions()
    copy = audit.score(audit.decode(last, target))
    require(copy == old["copy"], "Different copy baseline")
    (out/"motion").mkdir(exist_ok=True)
    arms = {}
    for arm in ("Base", "Grown"):
        if arm == "Grown":
            for predictor in (net, model.predictor):
                extend(predictor, "cuda").eval().requires_grad_(False)
        rows = {}
        for tick in TICKS:
            total = tick+100000
            if arm == "Base":
                path = checked(parent, files, f"motion/Ordinary_{total}.npz")
                weights = np.load(checked(parent, files, f"Ordinary/weights/{total}.npy"),
                                  allow_pickle=False)
                score = old["arms"]["Ordinary"]["scores"][str(total)]
            else:
                path = out/"motion"/f"Grown_{tick}.npz"
                weights = vector(out/arm, tick, 2*WIDTH)
                data = probes.forecast(codec, net, weights, cases, breakout)
                if tick == 0:
                    verifier.compare(checked(parent, files, "motion/Ordinary_100000.npz"), data)
                score = probes.store(path, data, truth)
            torch.nn.utils.vector_to_parameters(torch.from_numpy(weights).cuda(),
                                                model.predictor.parameters())
            verifier.compare(path, verifier.regenerate(model, inputs))
            _, images = audit.read(path)
            require(score == audit.score(audit.decode(images, target)), "Open pixel recount failed")
            rows[str(tick)] = score
            print(arm, tick, score["pct"], flush=True)
        ball = [rows[str(t)]["counts"]["ball"]["hits"] for t in TICKS[1:]]
        passed = acquired(copy["counts"]["ball"]["hits"], *ball, probes.TOTALS["ball"])
        arms[arm] = dict(scores=rows, ball_acquired=passed)
    archive(out/"motion.json", dict(copy=copy, arms=arms,
                                    displacement=displacement(out, parent, files)), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent", "vision"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
