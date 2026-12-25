"""Task 00447. Open tests at the original practice boundary, later checkpoints and autonomous play."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

import cursor_eval as play
import cursorblock_eval as block
import cursorblock_world as world
from cursorstretch import ARMS, DEMOS, END, PARENT, PLAY, PRACTICE, READOUT, START
from cursorteach_eval import totals
from deepgrowth_eval import vector
from deepgrowth_scores import identical
from folio_eval import archive
from priming_audit import require
from ratecontrol_check import manifest, verified
from salience import WIDTH
import square_eval
from stream_live import save


@torch.inference_mode()
def evaluate(out, parent, practice, vision, phase, follow=False):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Use the original evaluation device")
    files = manifest(practice, PRACTICE)
    previous = manifest(parent, PARENT)
    codec, net = play.initial(vision, "cuda")
    require(not any(m.training or any(p.requires_grad for p in m.parameters()) for m in (codec, net)),
            "Expected frozen evaluation")
    starts, blocks = play.trials(), world.trials()
    light, noise = square_eval.feedback(len(starts)), block.feedback()
    for prefix, layouts in (("", starts), ("block_", blocks)):
        path = verified(practice, files, f"arms/Explorer/forecasts/{prefix}0.npz")
        with np.load(path, allow_pickle=False) as ref:
            np.testing.assert_array_equal(ref["starts"], layouts, strict=True)

    def predict(history):
        return play.predict(codec, net, history, "cuda")

    def test(weights, dest, t, reference=None):
        require(weights.shape == (WIDTH,) and weights.dtype == np.float32 and np.isfinite(weights).all(),
                "Invalid predictor")
        dest.mkdir(parents=True, exist_ok=True)
        vector_to_parameters(torch.from_numpy(weights).cuda(), net.parameters())
        empty = square_eval.rollout(starts, predict, light)
        obstacle = block.rollout(blocks, predict, noise)
        np.testing.assert_array_equal(parameters_to_vector(net.parameters()).cpu().numpy(), weights, strict=True)
        for prefix, value in (("", empty), ("block_", obstacle)):
            if reference is not None:
                folder, age = reference
                with np.load(folder/f"forecasts/{prefix}{age}.npz", allow_pickle=False) as ref:
                    identical(dict(ref), value)
            save(dest/f"{prefix}{t}.npz", value)
        return totals(empty, obstacle)

    demos = phase == "demos"
    teachers = {name: {} for name in ARMS[1:]}
    for t in (DEMOS if demos else PLAY):
        for arm in ARMS:
            folder = out/("demos" if demos else "arms")/arm
            weights = vector(folder, t, WIDTH, follow)
            ref = None
            if demos and t == START:
                src = f"demos/{arm}"
                for prefix in ("", "block_"):
                    verified(parent, previous, f"{src}/forecasts/{prefix}{START}.npz")
                old = verified(parent, previous, f"{src}/weights/{START}.npy")
                np.testing.assert_array_equal(weights, np.load(old, allow_pickle=False), strict=True)
                ref = parent/src, START
            if not demos and t == 0:
                ref = out/"demos"/arm, END
                np.testing.assert_array_equal(weights, vector(*ref, WIDTH), strict=True)
            row = test(weights, folder/"forecasts", t, ref)
            print(phase, arm, t, "unassisted", row, flush=True)
        if not demos and t in READOUT:
            for arm in teachers:
                key = f"teacher/{t}.npy"
                weights = np.load(out/"arms"/arm/key, allow_pickle=False)
                if t == 0:
                    old = np.load(out/"demos"/arm/f"teacher/{END}.npy", allow_pickle=False)
                    np.testing.assert_array_equal(weights, old, strict=True)
                row = test(weights, out/"teachers"/arm, t)
                teachers[arm][str(t)] = row
                print(phase, arm, t, "teacher", row, flush=True)
    if not demos:
        archive(out/"teachers.json", teachers, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "practice", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--phase", choices=("demos", "play"), required=True)
    parser.add_argument("--follow", action="store_true")
    evaluate(**vars(parser.parse_args()))
