"""Task 00266 follow-up. Read the slow component around the final replay."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import cross_discs as X
from cross_eval import motion
from shift_train import initial, checkpoint, M


def evaluate(out, vision, dest):
    folder = out/"DualReplay"
    codec, predictor = initial(vision, "cuda")
    history, _ = X.cases()
    results = {}
    dest.mkdir(parents=True,exist_ok=False)
    for t in (0,245000,246000):
        live = checkpoint(folder,t,"Pixels")
        slow = torch.load(folder/f"slow_{t}.pt",map_location="cpu",weights_only=True)
        if (slow.dtype != torch.float64 or slow.shape != live["weights"].shape
                or not slow.isfinite().all() or (t==0)!=torch.equal(slow,live["weights"].double())):
            raise ValueError("Unexpected slow state")
        M.bind(slow.float().cuda(), predictor.parameters())
        pixels = motion(codec,predictor,history)["pixels"]
        if t==0:
            with np.load(folder/"Discs_forecast_0.npz",allow_pickle=False) as stored:
                np.testing.assert_array_equal(pixels,stored["pixels"],strict=True)
        with (dest/f"slow_{t}.npz").open("xb") as stream:
            np.savez_compressed(stream,pixels=pixels)
        scores=X.score(pixels)
        results[str(t)]=scores
        print(t,scores["food"]["hits"],scores["food"]["n"],flush=True)
    (dest/"summary.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("out","vision","dest"):
        parser.add_argument("--"+name,type=Path,required=True)
    torch.use_deterministic_algorithms(True)
    evaluate(**vars(parser.parse_args()))
