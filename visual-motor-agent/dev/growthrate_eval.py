"""Task 00430. Frozen tests always use all twelve blocks, including in Frozen."""
import argparse
from pathlib import Path

import numpy as np
import torch

from command_train import checked
import cursor_eval as play
from cursor_train import digest
from deepgrowth import extend, original, TICKS, WIDTH
from deepgrowth_eval import vector
from folio_eval import archive
from growthrate_train import GROWTH, RATES
from movecheck import SOURCE
from priming_audit import require
from ratecontrol import manifest
from square_eval import feedback, rollout
from stream_live import save


@torch.inference_mode()
def run(out, parent, growth, vision, follow):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Use the vm-00414 evaluation card")
    files = manifest(growth, GROWTH)
    source = manifest(parent, SOURCE)
    initial = np.load(checked(parent, source, "Ordinary/weights/100000.npy"), allow_pickle=False)
    with np.load(checked(growth, files, "Grown/forecasts/0.npz"), allow_pickle=False) as f:
        baseline = dict(f)
    codec, net = play.initial(vision, "cuda")
    extend(net, "cuda").eval().requires_grad_(False)
    require(not net.training and not codec.training and not any(
        p.requires_grad for m in (codec, net) for p in m.parameters()), "Expected frozen evaluation")
    starts = play.trials()
    light = feedback(len(starts))
    for t in TICKS:
        for arm in RATES:
            folder = out/arm
            w = vector(folder, t, 2*WIDTH, follow)
            if arm == "Frozen" or t == 0:
                np.testing.assert_array_equal(original(torch.from_numpy(w)).numpy(), initial, strict=True)
            torch.nn.utils.vector_to_parameters(torch.from_numpy(w).cuda(), net.parameters())
            data = rollout(starts, lambda x: play.predict(codec, net, x, "cuda"), light)
            if t == 0:
                require(set(data) == set(baseline), "Different forecast fields")
                for k in data:
                    np.testing.assert_array_equal(data[k], baseline[k], strict=True)
            require(digest(torch.nn.utils.parameters_to_vector(net.parameters()).cpu().numpy())
                    == digest(w), "Predictor moved during control")
            (folder/"forecasts").mkdir(exist_ok=True)
            save(folder/"forecasts"/f"{t}.npz", data)
            row = dict(tick=t, sha256=digest(w), **play.scores(data))
            archive(folder/f"test_{t}.json", row, False)
            print(arm, t, "first and second", row["held"]["hit"], row["held"]["second"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow", action="store_true")
    for flag in ("out", "parent", "growth", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
