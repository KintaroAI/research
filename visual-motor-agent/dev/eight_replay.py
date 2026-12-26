"""Task 00460. Replay each training prefix and check original live forecasts byte for byte."""
import argparse
from pathlib import Path
import tempfile

import numpy as np
import torch

from eight_train import train


def compare(folder, repeat, phase):
    def saved(root, name):
        return np.load(root/name, allow_pickle=False)
    live = ("forecasts.npy", "first.npy") if phase == "play" else ()
    for name in ("weights/500.npy", "losses.npy", *live):
        sample = saved(repeat, name)
        np.testing.assert_array_equal(saved(folder, name)[:len(sample)], sample, strict=True)
    for name in ("optimizer/500.npz", "stream.npz", "audit.npz"):
        with saved(folder, name) as old, saved(repeat, name) as new:
            if set(old.files) != set(new.files):
                raise ValueError("Archive fields changed")
            for key in new:
                x, y = old[key], new[key]
                if name == "stream.npz":
                    x = x[:500]
                if name == "audit.npz":
                    x = x[old["ticks"] <= 500]
                np.testing.assert_array_equal(x, y, strict=True)
    print("Matched", phase, "500 ticks, histories, 493 losses, weights, Adam moments and clock",
          "and all 4,000 original forecast frames" if live else "")


def replay(out, vision):
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory() as tmp, torch.cuda.stream(torch.cuda.Stream()):
        for phase in ("demo", "play"):
            train(Path(tmp), vision, phase, out)
            compare(out/phase, Path(tmp)/phase, phase)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vision", type=Path, required=True)
    args = ap.parse_args()
    replay(args.out, args.vision)
