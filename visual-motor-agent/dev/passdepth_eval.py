"""Task 00458. Compare frozen vision models with identical ordinary feedback."""
import argparse
from pathlib import Path

import numpy as np
import torch

from manyblocks import SAVES
from passdepth import BASELINE, PASSES
from ratecontrol_check import manifest, verified
from twopass_eval import frozen_loop, load_checkpoint


def evaluate(out, arm, baseline):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    folder = out/arm
    with np.load(verified(folder, manifest(baseline, BASELINE), "samples.npz"), allow_pickle=False) as f:
        data = dict(f)
    frozen_loop(folder, data, load_checkpoint(folder, arm, SAVES[-1], "cuda"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "baseline"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--arm", choices=PASSES, required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        evaluate(**vars(parser.parse_args()))
