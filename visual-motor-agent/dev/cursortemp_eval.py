"""Tasks 00441–00442. Test sampled learners with deterministic control and no familiarity."""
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
from cursortemp_train import ARMS, TRACE
from deepgrowth_eval import vector
from deepgrowth_scores import identical
from priming_audit import require
from ratecontrol import manifest
from salience import WIDTH
import square_eval
from stream_live import save


@torch.inference_mode()
def evaluate(out, practice, trace, vision, follow, repeat=False):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Use the original evaluation card")
    files = manifest(practice, PRACTICE)
    prior = manifest(trace, TRACE)
    codec, net = play.initial(vision, "cuda")
    require(not any(m.training or any(p.requires_grad for p in m.parameters())
                    for m in (codec, net)), "Expected frozen evaluation")
    standard, blocks = play.trials(), world.trials()
    lights, noise = square_eval.feedback(len(standard)), obstacle.feedback()

    def predict(history):
        return play.predict(codec, net, history, "cuda")

    for t in world.TICKS:
        # Compare the questions to the archived Trace run at every age.
        reference = {}
        for prefix in ("", "block_"):
            path = checked(trace, prior, f"arms/Trace/forecasts/{prefix}{t}.npz")
            with np.load(path, allow_pickle=False) as source:
                reference[prefix] = source["starts"]
        for arm in (("Repeat",) if repeat else ARMS):
            folder = out/"arms"/arm
            dest = folder/"forecasts"
            dest.mkdir(parents=True, exist_ok=True)
            weights = vector(folder, t, WIDTH, follow)
            torch.nn.utils.vector_to_parameters(torch.from_numpy(weights).cuda(), net.parameters())
            empty = square_eval.rollout(standard, predict, lights)
            blocked = obstacle.rollout(blocks, predict, noise)
            require(digest(torch.nn.utils.parameters_to_vector(net.parameters()).cpu().numpy())
                    == digest(weights), "Evaluation changed predictor")
            for prefix, data in (("", empty), ("block_", blocked)):
                name = f"{prefix}{t}.npz"
                np.testing.assert_array_equal(data["starts"], reference[prefix], strict=True)
                if t == 0:
                    path = checked(practice, files, "arms/Explorer/forecasts/"+name)
                    with np.load(path, allow_pickle=False) as source:
                        identical(dict(source), data)
                save(dest/name, data)
            hit = blocked["hit"]
            pairs = (hit[:72].reshape(36, 2) == 3).all(axis=1)
            print(arm, t, "unassisted empty pairs", (empty["hit"][:180, 1] > 0).sum(),
                  "obstacles", (hit > 0).sum(), "forced detours", (hit[72:216] > 0).sum(),
                  "three-turn pairs", pairs.sum(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "practice", "trace", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--repeat", action="store_true")
    evaluate(**vars(parser.parse_args()))
