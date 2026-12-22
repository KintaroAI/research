"""Task 00291. Record both forecasts, checking the original four-win trajectory."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

import band_data
from band_model import Router
import bursts_data
import confirm_eval
import confirm_train
from priming_audit import require
from stream_model import TIMES


def same(left, right):
    with left.open("rb") as a, right.open("rb") as b:
        require(hashlib.file_digest(a, "sha256").digest() == hashlib.file_digest(b, "sha256").digest(),
                f"Archive mismatch at {right}")


def record(out, cache, source, vision, reference):
    same(cache/"manifest.json",reference/"manifest.json")
    with np.load(reference/"band.npz") as old:
        for name in ("live","test"):
            np.testing.assert_array_equal(old[name],band_data.strips(name == "test"),strict=True)
        router = Router(old["live"][0],False,wins=3)
    policies = {"Four":4}
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        confirm_train.train(out,source,cache,vision,policies=policies,routers={"Four":router},
                            record=True)
    for stem in (*TIMES,"controller","live","trace"):
        name = f"Run/Four/{stem}.pt"
        same(out/name,reference/name)
    print("Matched vm-00275 Four checkpoints, updates, forecasts and controller")
    confirm_eval.evaluate(out,source,cache,vision,policies=policies,
                          test_mask=bursts_data.test_noise(),times=TIMES[-1:],record=True)
    for mode in ("Four","FourNoisy"):
        name = f"pages/{mode}_{TIMES[-1]}.npz"
        same(out/name,reference/name)
    for name in ("routes.npz","evidence.npz"):
        with np.load(out/name) as new, np.load(reference/name) as old:
            for k in new:
                np.testing.assert_array_equal(new[k],old[k],strict=True)
    print("Matched final open forecasts, error signals and routes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out","cache","source","vision","reference"):
        parser.add_argument("--"+key,type=Path,required=True)
    record(**vars(parser.parse_args()))
