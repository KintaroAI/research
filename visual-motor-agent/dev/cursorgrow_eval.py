"""Task 00450. Test both grew without changing their predictions, then track the student."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from correction_model import check_base
import cursor_eval as play
import cursorblock_eval as block
import cursorblock_world as world
from cursorgrow import PARENT, START, TICKS, READOUT, WIDTH
from cursorteach_eval import totals
from deepgrowth import extend
from deepgrowth_eval import vector
from deepgrowth_scores import identical
from priming_audit import require
from ratecontrol_check import manifest, verified
import square_eval
from stream_live import save


def parent_key(teacher, prefix):
    folder, age = ("teachers", 0) if teacher else ("demos", START)
    subdir = "" if teacher else "forecasts/"
    return f"{folder}/Ramp/{subdir}{prefix}{age}.npz"


@torch.inference_mode()
def evaluate(out, parent, vision, follow=False):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Use the original card")
    files = manifest(parent, PARENT)
    codec, net = play.initial(vision, "cuda")
    extend(net, "cuda").eval().requires_grad_(False)
    require(not any(m.training or any(p.requires_grad for p in m.parameters()) for m in (codec, net)),
            "Expected frozen evaluation")
    fixed = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    starts, blocks = play.trials(), world.trials()
    light, noise = square_eval.feedback(len(starts)), block.feedback()

    def predict(history):
        return play.predict(codec, net, history, "cuda")

    folder = out/"demos"/"Ramp"
    for t in TICKS:
        student = vector(folder, t, 2*WIDTH, follow)
        for teacher in ((False, True) if t in READOUT else (False,)):
            weights = np.load(folder/f"teacher/{t}.npy", allow_pickle=False) if teacher else student
            require(weights.dtype == np.float32 and weights.shape == (2*WIDTH,) and np.isfinite(weights).all(),
                    "Invalid grown predictor")
            vector_to_parameters(torch.from_numpy(weights).cuda(), net.parameters())
            empty = square_eval.rollout(starts, predict, light)
            obstacle = block.rollout(blocks, predict, noise)
            dest = out/"teachers"/"Ramp" if teacher else folder/"forecasts"
            dest.mkdir(parents=True, exist_ok=True)
            for prefix, value in (("", empty), ("block_", obstacle)):
                if t == START:
                    path = verified(parent, files, parent_key(teacher, prefix))
                    with np.load(path, allow_pickle=False) as ref:
                        identical(dict(ref), value)
                save(dest/f"{prefix}{t}.npz", value)
            check_base(codec, fixed)
            np.testing.assert_array_equal(parameters_to_vector(net.parameters()).cpu().numpy(), weights, strict=True)
            print(t, "teacher" if teacher else "student", totals(empty, obstacle), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--follow", action="store_true")
    evaluate(**vars(parser.parse_args()))
