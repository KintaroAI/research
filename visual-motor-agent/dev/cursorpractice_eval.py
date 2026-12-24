"""Task 00438. Frozen vm-00422 tests and a matched obstacle-free route for both studies."""
import argparse
from pathlib import Path

import numpy as np
import torch

from command_train import checked
import cursor_eval as play
from cursor_train import digest
import cursorblock_eval as block
import cursorblock_world as world
from deepgrowth_eval import vector
from movecheck import SOURCE
from priming_audit import require
from ratecontrol import manifest
from salience import WIDTH
import square_eval
from stream_live import save

BLOCKS = "2ddcd222d9a70a8b06d9823a500d4a1ed27454553a6b9c475bf78517a0ceff24"
CLEAR = (0, 75000, 100000)


def off_route(standard):
    """One reserved neighbor of each goal, clear of the demonstrated path."""
    rows = []
    for cursor, goal, _ in standard[:180]:
        h, v = world.reserved(int(goal))
        b = h if cursor//6 != goal//6 else v
        rows.append((cursor, goal, b))
    return np.asarray(rows, np.int16)


@torch.inference_mode()
def evaluate(out, parent, blocks, vision, follow):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Use the original evaluation card")
    files, old = manifest(parent, SOURCE), manifest(blocks, BLOCKS)
    codec, net = play.initial(vision, "cuda")
    require(not any(m.training or any(p.requires_grad for p in m.parameters())
                    for m in (codec, net)), "Expected frozen evaluation")
    standard = play.trials()
    light = square_eval.feedback(len(standard))
    tests, noise = world.trials(), block.feedback()
    clear = off_route(standard)

    def predict(history):
        return play.predict(codec, net, history, "cuda")

    def check_weights(w):
        require(digest(torch.nn.utils.parameters_to_vector(net.parameters()).cpu().numpy())
                == digest(w), "Evaluation changed predictor")

    def control(w, dest):
        data = block.rollout(clear, predict, light[:180, :12])
        check_weights(w)
        save(dest, dict(data, weights_sha256=np.array(digest(w))))
        return int((data["hit"] > 0).sum())

    for t in world.TICKS:
        for arm in world.ARMS:
            folder = out/"arms"/arm
            w = vector(folder, t, WIDTH, follow)
            torch.nn.utils.vector_to_parameters(torch.from_numpy(w).cuda(), net.parameters())
            empty = square_eval.rollout(standard, predict, light)
            data = block.rollout(tests, predict, noise)
            check_weights(w)
            dest = folder/"forecasts"
            dest.mkdir(exist_ok=True)
            save(dest/f"{t}.npz", empty)
            save(dest/f"block_{t}.npz", data)
            pairs = (data["hit"][:72].reshape(36, 2) == 3).all(axis=1)
            print(arm, t, "unassisted Standard pairs", (empty["hit"][:180, 1] > 0).sum(),
                  "obstacle hits", (data["hit"] > 0).sum(), "three-turn pairs", pairs.sum(), flush=True)
            if t in CLEAR:
                new_hits = control(w, dest/f"clear_{t}.npz")
                # The prior control is newly evaluated from archived weights. No vm-00422
                # outputs are modified and none of these tests feed either training run.
                for name in (f"weights/{t}.npy", f"state_{t}.json"):
                    checked(blocks, old, f"arms/{arm}/{name}")
                baseline = vector(blocks/"arms"/arm, t, WIDTH)
                if t == 0:
                    source = checked(parent, files, "Ordinary/weights/100000.npy")
                    np.testing.assert_array_equal(baseline, np.load(source, allow_pickle=False), strict=True)
                torch.nn.utils.vector_to_parameters(torch.from_numpy(baseline).cuda(), net.parameters())
                old_hits = control(baseline, dest/f"prior_clear_{t}.npz")
                print(arm, t, "off-route single-target hits vm423 and vm422", new_hits, old_hits, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "blocks", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--follow", action="store_true")
    evaluate(**vars(parser.parse_args()))
