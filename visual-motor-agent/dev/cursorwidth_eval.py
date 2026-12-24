"""Task 00432. Match frozen square control across six independent model sizes."""
import argparse
from pathlib import Path

import numpy as np
import torch

import cursor_eval as play
from cursor_train import digest
from cursorwidth_train import predictor, TICKS, WIDTHS
from deepgrowth_eval import vector
from folio_eval import archive
from movecheck import SOURCE
from priming_audit import require
from ratecontrol import manifest
import shared_vision
from square_eval import feedback, rollout
from stream_live import save


@torch.inference_mode()
def run(out, parent, vision, follow):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Unexpected evaluation device")
    manifest(parent, SOURCE)
    codec = shared_vision.load("cuda", folder=vision)
    starts = play.trials()
    light = feedback(len(starts))
    reference = None
    for width in WIDTHS:
        folder = out/f"W{width}"
        net = predictor(width, "cuda").eval().requires_grad_(False)
        size = sum(p.numel() for p in net.parameters())
        require(not codec.training and not net.training and not any(
            p.requires_grad for model in (codec, net) for p in model.parameters()), "Unfrozen evaluation")
        for t in TICKS:
            w = vector(folder, t, size, follow)
            if t == 0:
                fresh = torch.nn.utils.parameters_to_vector(net.parameters()).cpu().numpy()
                np.testing.assert_array_equal(fresh, w, strict=True)
            torch.nn.utils.vector_to_parameters(torch.from_numpy(w).cuda(), net.parameters())
            data = rollout(starts, lambda x: play.predict(codec, net, x, "cuda"), light)
            if t == 0:
                if reference is None:
                    reference = data
                else:
                    require(set(reference) == set(data), "Unexpected initial forecasts")
                    for k in data:
                        np.testing.assert_array_equal(reference[k], data[k], strict=True)
            require(digest(torch.nn.utils.parameters_to_vector(net.parameters()).cpu().numpy())
                    == digest(w), "Predictor changed during gameplay")
            (folder/"forecasts").mkdir(exist_ok=True)
            save(folder/"forecasts"/f"{t}.npz", data)
            row = dict(tick=t, sha256=digest(w), **play.scores(data))
            archive(folder/f"test_{t}.json", row, False)
            print(folder.name, t, "first and second", row["held"]["hit"], row["held"]["second"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow", action="store_true")
    for flag in ("out", "parent", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
