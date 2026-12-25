"""Supplementary first-pass scores at saved vm444 checkpoints. No further training."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from manyblocks import SAVES as CHECKPOINTS
from movingboard_eval import repeat, samples
from movingboard_scores import readout
from twopass_eval import load_checkpoint


@torch.inference_mode()
def run(out):
    data = samples(out)
    with (out/"learning.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["update", "sigma", "boards", "commands", "both", "frames", "cursor_frames",
                         "goal_frames", "block_frames", "command_frames", "board_mae"])
        for tick in CHECKPOINTS:
            model = load_checkpoint(out/"Moving", "Moving", tick, "cuda")
            for sigma in (0, 25):
                frames, traces = repeat(model, data, "Speckled", sigma, "cuda", saves=(1,), capture=False)
                image = frames[1]
                if tick == CHECKPOINTS[-1]:
                    path = out/"Moving"/"frames"/f"Speckled_{sigma}_1.npz"
                    with np.load(path, allow_pickle=False) as f:
                        np.testing.assert_array_equal(image, f["frames"], strict=True)
                masks = readout(image, data["starts"], data["actions"], True)
                for k, v in masks.items():
                    np.testing.assert_array_equal(v, traces[k][0], strict=True)
                board = masks["exact"]
                command = masks["winner"] & masks["bright"]
                joint = board & command
                error = np.abs(image.astype(np.int16)-data["Speckled_0"])[..., 16:, 8:56].mean()
                row = [tick, sigma, board.all(1).sum(), command.all(1).sum(), joint.all(1).sum(),
                       joint.sum(), masks["cursor"].sum(), masks["goal"].sum(), masks["block"].sum(),
                       command.sum(), error]
                print(*row)
                writer.writerow(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.cuda.stream(torch.cuda.Stream()):
        run(parser.parse_args().out)
