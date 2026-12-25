"""Task 00449. Test each student with sampling disabled, including the shared post-click grid."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from correction_model import check_base
import cursor_eval as play
import cursorblock_eval as block
import cursorblock_world as world
from cursorfork_eval import rollout, scores
from cursorsoft import AGE, ARMS, END, PARENT, TICKS, reference
from cursorteach_eval import totals
from deepgrowth_eval import vector
from deepgrowth_scores import identical
from priming_audit import require
from ratecontrol_check import manifest, verified
from salience import WIDTH
import square_eval
from stream_live import save


@torch.inference_mode()
def evaluate(out, parent, fork, vision, follow=False):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Use the original evaluation device")
    files = manifest(parent, PARENT)
    codec, net = play.initial(vision, "cuda")
    require(not any(m.training or any(p.requires_grad for p in m.parameters()) for m in (codec, net)),
            "Expected frozen evaluation")
    fixed = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    starts, blocks = play.trials(), world.trials()
    light, noise = square_eval.feedback(len(starts)), block.feedback()
    with np.load(reference(fork, "Ramp/grid/inputs.npz"), allow_pickle=False) as source:
        inputs = dict(source)

    def predict(history):
        return play.predict(codec, net, history, "cuda")

    for t in TICKS:
        for arm in ARMS:
            folder = out/"arms"/arm
            weights = vector(folder, t, WIDTH, follow)
            vector_to_parameters(torch.from_numpy(weights).cuda(), net.parameters())
            empty = square_eval.rollout(starts, predict, light)
            obstacle = block.rollout(blocks, predict, noise)
            dest = folder/"forecasts"
            dest.mkdir(exist_ok=True)
            for prefix, value in (("", empty), ("block_", obstacle)):
                if t == 0:
                    path = verified(parent, files, f"arms/Ramp/forecasts/{prefix}{AGE}.npz")
                    with np.load(path, allow_pickle=False) as ref:
                        identical(dict(ref), value)
                save(dest/f"{prefix}{t}.npz", value)
            print(arm, t, "unassisted", totals(empty, obstacle), flush=True)
            if t == END:
                grid = folder/"grid"
                grid.mkdir(exist_ok=True)
                for mode in ("carry_off", "carry_on"):
                    data = rollout(inputs, mode, lambda batch: scores(batch, codec, net))
                    save(grid/f"{mode}.npz", data)
                    print(arm, t, mode, "grid hits", np.count_nonzero(data["hit"]), flush=True)
            check_base(codec, fixed)
            np.testing.assert_array_equal(parameters_to_vector(net.parameters()).cpu().numpy(), weights, strict=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "fork", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--follow", action="store_true")
    evaluate(**vars(parser.parse_args()))
