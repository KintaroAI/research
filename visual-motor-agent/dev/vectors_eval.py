"""Task 00302. Compare a frozen predictor with a view using private parameter values."""
import argparse
from pathlib import Path

import numpy as np
import torch

import assignment_eval as E
from priming_audit import require
from trace_train import original


def reconstruct(base, indices, values):
    """Private coordinates contain replacement values. Every other weight stays shared."""
    require(base.ndim == 1 and base.dtype == np.float32 and np.isfinite(base).all(),
            "Invalid frozen predictor")
    require(indices.ndim == 1 and indices.dtype == np.int64 and len(indices) > 0
            and 0 <= indices[0] and indices[-1] < len(base) and (indices[1:] > indices[:-1]).all(),
            "Invalid private indices")
    require(values.shape == indices.shape and values.dtype == np.float32 and np.isfinite(values).all(),
            "Invalid private values")
    view = base.copy()
    view[indices] = values
    return view


@torch.inference_mode()
def evaluate(folder, vision, discs, ticks):
    torch.use_deterministic_algorithms(True)
    codec, net = E.initial(vision, "cuda")
    state, _ = original(discs, 960000)
    base = state["weights"].numpy()
    require(base.shape == (sum(p.numel() for p in net.parameters()),), "Wrong predictor width")
    cases = {w: E.inputs(codec, w) for w in E.WORLDS}
    # Cache the frozen candidate only. Build every alternative afresh from the parent.
    first = E.candidate(codec, net, base, cases)
    for tick in ticks:
        with np.load(folder/f"{tick}.npz", allow_pickle=False) as f:
            view = reconstruct(base, f["indices"], f["values"])
        if tick == 0:
            np.testing.assert_array_equal(view, base, strict=True)
        second = E.candidate(codec, net, view, cases)
        arrays = {key: np.stack((value, second[key])) for key, value in first.items()}
        for world in E.WORLDS:
            arrays[world+"_choice"] = E.choose(arrays[world+"_loss"])
        E.save(folder/f"test_{tick}.npz", arrays)
        print(folder.name, tick, "forecasts saved", flush=True)


if __name__ == "__main__":
    from vectors_train import ARMS, SAVES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--discs", type=Path)
    parser.add_argument("--vision", type=Path)
    parser.add_argument("--ticks", type=int, choices=SAVES, nargs="+", default=SAVES)
    parser.add_argument("--only", choices=("eval", "score"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if len(set(args.ticks)) != len(args.ticks) or args.workers < 1:
        parser.error("Require unique ticks and a positive worker count")
    folder = args.out/args.arm
    if args.only != "score":
        if args.vision is None or args.discs is None:
            parser.error("Evaluation requires --vision and --discs")
        evaluate(folder, args.vision, args.discs, args.ticks)
    if args.only != "eval":
        E.score(folder, args.ticks, 2, args.workers)
