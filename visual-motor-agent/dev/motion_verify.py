"""Task 00223. Replay the four new runs from saved weights and compare pixels and routes."""
import argparse
from pathlib import Path

import numpy as np
import torch

from motion_eval import E, M, load


def verify(out, *, runs=M.RUNS, loader=load):
    histories = {(i, p): torch.from_numpy(E.observed(E.W.exam(seed, p))).cuda()
                 for i, seed in enumerate(E.W.OPEN_SEEDS) for p in range(6)}
    scored = movies = routed = 0
    for run in runs:
        for tick in E.T.STEPS:
            model = loader(out, run, tick, "cuda")
            for ablate in ((False, True) if tick == 60000 else (False,)):
                name = "ablate.npz" if ablate else f"forecast_{tick}.npz"
                with np.load(out / run / name, allow_pickle=False) as data:
                    images = data["images"]
                    paths = None if ablate else data["paths"]
                for (i, p), frame in histories.items():
                    predicted, choices = E.rollout(model, frame, ablate)
                    label = f"{run} {name} recording {i} assignment {p}"
                    saved = predicted[:, [7, 15, 31]].cpu().numpy()
                    np.testing.assert_array_equal(saved, images[i, p], err_msg=label)
                    scored += len(saved)*3
                    if not ablate:
                        np.testing.assert_array_equal(choices.cpu().numpy(), paths[i, p], err_msg=label)
                        routed += len(saved)
                        if tick == 60000 and (E.W.OPEN_SEEDS[i], p) == (1001, 3):
                            movie = np.load(out / run / "movie.npy", allow_pickle=False)
                            np.testing.assert_array_equal(predicted.cpu().numpy(), movie, err_msg=label)
                            movies += len(movie)*32
            print(f"{run} {tick} reproduced", flush=True)
    print(f"Reproduced {scored:,} scored images, {routed:,} first-pass route maps and {movies:,} movie frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    verify(**vars(parser.parse_args()))
