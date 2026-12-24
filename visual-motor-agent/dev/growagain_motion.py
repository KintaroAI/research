"""Task 00431. Score open motion after slow learning and successive growth."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from command_motion import acquired
from command_reference import distance
from command_train import checked
from deepgrowth import PREFIX
from deepgrowth_eval import vector
from folio_eval import archive
from growagain_train import START, SIZE, RATES, MIDDLE, FRESH, build
from growthrate_train import GROWTH
from movecheck import SOURCE
from priming_audit import require
from ratecontrol import manifest
import tencontest_eval as probes
import tencontest_open as audit
import tencontest_verify as verifier

POINTS = (0, 100000, 100500, 110000, 200000)


def within(current, ref, key):
    a, b = current["counts"][key], ref["counts"][key]
    n = b["n"]
    require(a["n"] == n and n > 0 and 0 <= a["hits"] <= n and 0 <= b["hits"] <= n,
            "Invalid denominator or hit count")
    return 10*(b["hits"] - a["hits"]) <= n


def checks(arm, rows, baselines, copied):
    first, last = rows["100000"], rows["200000"]
    pre, post = (v["counts"]["ball"]["hits"] for v in (first, last))
    ball = acquired(copied["counts"]["ball"]["hits"], pre, post, probes.TOTALS["ball"])
    if arm == "Slow":
        target = baselines["Hundredth"]["scores"]
        comparisons = {k: within(first, target["100000"], k) for k in ("food", "poison")}
        comparisons["ball"] = within(last, target["200000"], "ball")
    else:
        require(arm == "Again", "Unknown treatment")
        comparisons = {k: within(last, first, k) for k in ("food", "poison")}
        comparisons["ball"] = within(last, baselines["Grown"]["scores"]["200000"], "ball")
    return dict(ball_acquired=ball, within_ten=comparisons, motion_pass=ball and all(comparisons.values()))


def portions(arm, w):
    if arm == "Slow":
        return {"cursor": w}
    return dict(cursor=np.concatenate((w[:PREFIX], w[FRESH.stop:])),
                discs=w[MIDDLE], breakout=w[FRESH])


@torch.inference_mode()
def run(out, parent, growth, rates, vision, follow):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Expected original probe hardware")
    manifest(parent, SOURCE)
    old = manifest(growth, GROWTH)
    src = manifest(rates, RATES)
    previous = json.loads(checked(rates, src, "motion.json").read_text())
    controls = {a: previous["arms"][a] for a in ("Base", "Grown", "Hundredth")}
    ref = {"Slow": checked(growth, old, "motion/Grown_0.npz"),
           "Again": checked(rates, src, "motion/Hundredth_100000.npz")}
    codec, net = probes.initial(vision, "cuda")
    cases = {w: probes.base.inputs(codec, w) for w in ("A", "Discs")}
    breakout = probes.court_inputs(codec)
    truth = probes.targets("right")[1]["correct"]
    model = verifier.folio_check.initial(vision).cuda()
    inputs = verifier.encode(model)
    target, last = audit.questions()
    copy = audit.score(audit.decode(last, target))
    require(copy == previous["copy"], "Copy reference changed")
    (out/"motion").mkdir(exist_ok=True)
    arms, displacement = dict(controls), {}
    for arm, begin in START.items():
        for predictor in (net, model.predictor):
            build(predictor, arm, "cuda").eval().requires_grad_(False)
        rows, drift = {}, {}
        for t in POINTS:
            if t < begin:
                continue
            path = out/"motion"/f"{arm}_{t}.npz"
            w = vector(out/arm, t, SIZE[arm], follow)
            parts = portions(arm, w)
            data = probes.forecast(codec, net, w, cases, breakout)
            if t == begin:
                verifier.compare(ref[arm], data)
                original = parts
            else:
                drift[str(t)] = {k: distance(original[k], x) for k, x in parts.items()}
            score = probes.store(path, data, truth)
            torch.nn.utils.vector_to_parameters(torch.from_numpy(w).cuda(), model.predictor.parameters())
            verifier.compare(path, verifier.regenerate(model, inputs))
            _, images = audit.read(path)
            require(score == audit.score(audit.decode(images, target)), "Open pixel recount failed")
            if t == begin:
                require(score == controls["Hundredth"]["scores"][str(begin)], "Different initial skill")
            rows[str(t)] = score
            print(arm, t, score["pct"], flush=True)
        arms[arm] = dict(scores=rows, **checks(arm, rows, controls, copy))
        displacement[arm] = drift
    archive(out/"motion.json", dict(number=416, arms=arms, displacement=displacement, copy=copy), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow", action="store_true")
    for flag in ("out", "parent", "growth", "rates", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
