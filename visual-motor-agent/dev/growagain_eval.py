"""Task 00431. Compare six and eighteen blocks against their exact starting forecasts."""
import argparse
from pathlib import Path

import numpy as np
import torch

from command_train import checked
import cursor_eval as play
from cursor_train import digest
from deepgrowth import TICKS
from deepgrowth_eval import vector
from folio_eval import archive
from growagain_train import START, SIZE, RATES, build, inherited
from growthrate_train import GROWTH
from movecheck import SOURCE
from priming_audit import require
from ratecontrol import manifest
from square_eval import feedback, rollout
from stream_live import save


def branch(arm, parent, growth, rates):
    """Reference weights and closed-loop game immediately before each intervention."""
    if arm == "Slow":
        src = checked(parent, manifest(parent, SOURCE), "Ordinary/weights/100000.npy")
        ref = checked(growth, manifest(growth, GROWTH), "Grown/forecasts/0.npz")
    else:
        files = manifest(rates, RATES)
        src = checked(rates, files, "Hundredth/weights/100000.npy")
        ref = checked(rates, files, "Hundredth/forecasts/100000.npz")
    return np.load(src, allow_pickle=False), ref


@torch.inference_mode()
def run(out, parent, growth, rates, vision, follow):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Different evaluation card")
    starts = play.trials()
    light = feedback(len(starts))
    for arm, begin in START.items():
        original, ref = branch(arm, parent, growth, rates)
        codec, net = play.initial(vision, "cuda")
        build(net, arm, "cuda").eval().requires_grad_(False)
        require(not net.training and not codec.training and not any(
            p.requires_grad for m in (codec, net) for p in m.parameters()), "Unfrozen predictor")
        folder = out/arm
        for t in TICKS:
            if t < begin:
                continue
            w = vector(folder, t, SIZE[arm], follow)
            if t == begin:
                old = inherited(torch.from_numpy(w)).numpy() if arm == "Again" else w
                np.testing.assert_array_equal(old, original, strict=True)
            torch.nn.utils.vector_to_parameters(torch.from_numpy(w).cuda(), net.parameters())
            data = rollout(starts, lambda x: play.predict(codec, net, x, "cuda"), light)
            if t == begin:
                with np.load(ref, allow_pickle=False) as f:
                    require(set(data) == set(f), "Unexpected forecast fields")
                    for k in data:
                        np.testing.assert_array_equal(data[k], f[k], strict=True)
            require(digest(torch.nn.utils.parameters_to_vector(net.parameters()).cpu().numpy())
                    == digest(w), "Predictor changed during assessment")
            (folder/"forecasts").mkdir(exist_ok=True)
            save(folder/"forecasts"/f"{t}.npz", data)
            row = dict(tick=t, sha256=digest(w), **play.scores(data))
            archive(folder/f"test_{t}.json", row, False)
            print(arm, t, "first and second", row["held"]["hit"], row["held"]["second"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow", action="store_true")
    for flag in ("out", "parent", "growth", "rates", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
