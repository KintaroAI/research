"""Task 00444. Test each student alone, then read the two moving teachers separately."""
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
from cursorteach_train import ARMS
from deepgrowth_eval import vector
from deepgrowth_scores import identical
from folio_eval import archive
from priming_audit import require
from ratecontrol import manifest
from salience import WIDTH
import square_eval
from stream_live import save


def totals(empty, blocked):
    hit = blocked["hit"]
    return dict(empty=int((empty["hit"][:180, 1] > 0).sum()), obstacles=int((hit > 0).sum()),
                detours=int((hit[72:216] > 0).sum()),
                pairs=int((hit[:72].reshape(36, 2) == 3).all(axis=1).sum()))


@torch.inference_mode()
def evaluate(out, practice, vision, follow, control=False, mean=False):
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

    def test(weights, dest, t):
        require(weights.shape == (WIDTH,) and weights.dtype == np.float32 and
                np.isfinite(weights).all(), "Invalid predictor")
        dest.mkdir(parents=True, exist_ok=True)
        torch.nn.utils.vector_to_parameters(torch.from_numpy(weights).cuda(), net.parameters())
        empty = square_eval.rollout(standard, predict, lights)
        blocked = obstacle.rollout(blocks, predict, noise)
        require(digest(torch.nn.utils.parameters_to_vector(net.parameters()).cpu().numpy())
                == digest(weights), "Evaluation changed predictor")
        for prefix, data in (("", empty), ("block_", blocked)):
            name = f"{prefix}{t}.npz"
            path = checked(practice, files, "arms/Explorer/forecasts/"+name)
            with np.load(path, allow_pickle=False) as source:
                np.testing.assert_array_equal(source["starts"], data["starts"], strict=True)
                if t == 0:
                    identical(dict(source), data)
            save(dest/name, data)
        return totals(empty, blocked)

    require(not (control and mean), "Choose one experiment")
    arms = ("Mean",) if mean else ("Control",) if control else ARMS
    for t in world.TICKS:
        for arm in arms:
            folder = out/"arms"/arm
            result = test(vector(folder, t, WIDTH, follow), folder/"forecasts", t)
            print(arm, t, "unassisted", result, flush=True)

    if control:
        return

    # Supplementary open readout. These forecasts never enter the student's history.
    teachers = {}
    for arm in (("Mean",) if mean else ("Slow", "Reward")):
        teachers[arm] = {}
        for t in world.TICKS[-3:]:
            weights = np.load(out/"arms"/arm/"teacher"/f"{t}.npy", allow_pickle=False)
            result = test(weights, out/"teachers"/arm, t)
            teachers[arm][str(t)] = result
            print(arm, "teacher", t, result, flush=True)
    archive(out/"teachers.json", teachers, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "practice", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--mean", action="store_true", help="Evaluate the vm-00430 student and teacher")
    evaluate(**vars(parser.parse_args()))
