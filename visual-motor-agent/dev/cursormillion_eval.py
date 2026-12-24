"""Task 00433. Frozen tests during continued game practice, with exact 100k anchors."""
import argparse
from pathlib import Path

import numpy as np
import torch

from command_train import checked
import cursor_eval as play
from cursor_train import digest
from cursorwidth_train import predictor, WIDTHS
from cursormillion_train import PREVIOUS, START, TICKS
from deepgrowth_eval import vector
from folio_eval import archive
from movecheck import SOURCE
from priming_audit import require
from ratecontrol import manifest
import shared_vision
from square_eval import feedback, rollout
from stream_live import save


@torch.inference_mode()
def run(out, parent, widths, vision, follow):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Unexpected evaluation device")
    manifest(parent, SOURCE)
    files = manifest(widths, PREVIOUS)
    codec = shared_vision.load("cuda", folder=vision)
    starts = play.trials()
    light = feedback(len(starts))
    nets = {d: predictor(d, "cuda").eval().requires_grad_(False) for d in WIDTHS}
    require(not any(m.training or any(p.requires_grad for p in m.parameters())
                    for m in (codec, *nets.values())), "Unfrozen evaluation")
    for t in TICKS:
        for d, net in nets.items():
            arm = f"W{d}"
            folder = out/arm
            w = vector(folder, t, sum(p.numel() for p in net.parameters()), follow)
            torch.nn.utils.vector_to_parameters(torch.from_numpy(w).cuda(), net.parameters())
            data = rollout(starts, lambda x: play.predict(codec, net, x, "cuda"), light)
            if t == START:
                prior = checked(widths, files, f"{arm}/forecasts/{t}.npz")
                with np.load(prior, allow_pickle=False) as f:
                    require(set(f) == set(data), "Different starting forecast fields")
                    for key in data:
                        np.testing.assert_array_equal(f[key], data[key], strict=True)
            require(digest(torch.nn.utils.parameters_to_vector(net.parameters()).cpu().numpy())
                    == digest(w), "Predictor changed during gameplay")
            (folder/"forecasts").mkdir(exist_ok=True)
            save(folder/"forecasts"/f"{t}.npz", data)
            row = dict(tick=t, sha256=digest(w), **play.scores(data))
            archive(folder/f"test_{t}.json", row, False)
            print(arm, t, "first and second", row["held"]["hit"], row["held"]["second"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow", action="store_true")
    for flag in ("out", "parent", "widths", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
