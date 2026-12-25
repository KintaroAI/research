"""Tasks 00439 and 00443. Score Explorer after a click-dependent rate change without online learning or action help."""
import argparse
from pathlib import Path

import numpy as np
import torch

from command_train import checked
import cursor_eval as play
from cursor_train import digest
import cursorblock_eval as obstacle
import cursorblock_world as world
from cursorboost_train import PRACTICE
from deepgrowth_eval import vector
from deepgrowth_scores import identical
from priming_audit import require
from ratecontrol import manifest
from salience import WIDTH
import square_eval
from stream_live import save


@torch.inference_mode()
def evaluate(out, practice, vision, follow, dip=False):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Use the original evaluation card")
    files = manifest(practice, PRACTICE)
    codec, net = play.initial(vision, "cuda")
    require(not any(m.training or any(p.requires_grad for p in m.parameters())
                    for m in (codec, net)), "Expected frozen evaluation")
    standard, blocks = play.trials(), world.trials()
    lights, noise = square_eval.feedback(len(standard)), obstacle.feedback()

    def predict(history):
        return play.predict(codec, net, history, "cuda")

    folder = out/"arms"/"Explorer"
    dest = folder/"forecasts"
    dest.mkdir(parents=True, exist_ok=True)
    for t in world.TICKS:
        weights = vector(folder, t, WIDTH, follow)
        torch.nn.utils.vector_to_parameters(torch.from_numpy(weights).cuda(), net.parameters())
        empty = square_eval.rollout(standard, predict, lights)
        blocked = obstacle.rollout(blocks, predict, noise)
        require(digest(torch.nn.utils.parameters_to_vector(net.parameters()).cpu().numpy())
                == digest(weights), "Evaluation changed predictor")
        for prefix, data in (("", empty), ("block_", blocked)):
            name = f"{prefix}{t}.npz"
            if t == 0:
                path = checked(practice, files, "arms/Explorer/forecasts/"+name)
                with np.load(path, allow_pickle=False) as source:
                    identical(dict(source), data)
            save(dest/name, data)
        hit = blocked["hit"]
        pairs = (hit[:72].reshape(36, 2) == 3).all(axis=1)
        print("Dip" if dip else "Boost", t, "unassisted empty pairs", (empty["hit"][:180, 1] > 0).sum(),
              "obstacles", (hit > 0).sum(), "forced detours", (hit[72:216] > 0).sum(),
              "three-turn pairs", pairs.sum(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "practice", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--dip", action="store_true")
    evaluate(**vars(parser.parse_args()))
