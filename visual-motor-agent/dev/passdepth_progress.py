"""Descriptive learning curve for vm443's already saved checkpoints. No updates."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

import cmdtexture
from manyblocks import SAVES
from passdepth import BASELINE, PASSES
from priming_audit import require
from ratecontrol_check import manifest, verified
from twopass_eval import load_checkpoint


def collect(model, images, data):
    """Replay the first ten ordinary passes using the original batch boundaries."""
    parts = []
    ids = (data["actions"][:, None] == cmdtexture.COMMANDS).argmax(1)
    for sl, take in cmdtexture.batches("Speckled"):
        readout = cmdtexture.ManyReadout(*(torch.as_tensor(x[sl], device="cuda")
                                          for x in (data["Speckled_0"], data["starts"], ids)))
        _, metrics = cmdtexture.loop(model, torch.as_tensor(images[sl], device="cuda"),
                                     readout, saves=(10,), capture=False)
        parts.append({k: v[:, take] for k, v in metrics.items()})
    return {k: np.concatenate([p[k] for p in parts], axis=1) for k in parts[0]}


def rows(trace):
    board = trace["exact_frames"] == 4
    command = trace["command_correct"] & ~trace["lit_below_threshold"]
    require(board.shape == command.shape == (10, cmdtexture.N), "Invalid curve length")
    both = board & command
    for t in (1, 2, 5, 10):
        i = t-1
        yield [t, int(board[i].sum()), int(command[i].sum()), int(both[:t].all(0).sum()),
               float(trace["board_error"][i].mean()/(4*48*48))]


@torch.inference_mode()
def run(out, baseline):
    files = manifest(baseline, BASELINE)
    with np.load(verified(baseline, files, "samples.npz"), allow_pickle=False) as f:
        data = {k: f[k] for k in ("actions", "starts", "Speckled_0", "Speckled_25")}
    with (out/"learning.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["model", "updates", "training_passes_per_batch_times_updates", "sigma", "pass",
                         "board", "command", "both_throughout", "board_mae"])
        for arm, depth in {"Twice": 2, **PASSES}.items():
            folder = baseline/arm if arm == "Twice" else out/arm
            for tick in SAVES:
                if arm == "Twice":
                    verified(baseline, files, f"Twice/vision_{tick}.pt")
                model = load_checkpoint(folder, arm, tick, "cuda")
                for sigma in cmdtexture.SIGMAS:
                    key = f"Speckled_{sigma}"
                    trace = collect(model, data[key], data)
                    if tick == SAVES[-1]:
                        name = f"trace_{key}.npz"
                        path = verified(baseline, files, name) if arm == "Twice" else folder/name
                        with np.load(path, allow_pickle=False) as z:
                            for k, v in trace.items():
                                np.testing.assert_array_equal(v, z[k][:10], strict=True)
                    for row in rows(trace):
                        writer.writerow([arm, tick, depth*tick, sigma, *row])
                    print(arm, tick, sigma, "correct boards, commands, uninterrupted both, board MAE at 10", *row[1:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "baseline"):
        parser.add_argument("--"+key, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.cuda.stream(torch.cuda.Stream()):
        run(**vars(parser.parse_args()))
