"""Task 00411. Past-only model selection, independent from scoring the actual future."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import vector_to_parameters

from challenge_bank import archive
from cliptime_eval import byte
from folio_check import require
from folio_train import initial
import motiontime as M
from patchlearn import ARMS, IDS, patch_error


def routing(costs, local):
    """True denotes T10. Break patch ties with the global winner, global ties with T8."""
    whole = costs[:, 1] < costs[:, 0]
    a, b = local.unbind(1)
    hard = (b < a) | ((a == b) & whole[:, None, None])
    return whole, hard


def batch(codec, net, vectors, x):
    # Keep the convolution batch shape identical to the archived histories.
    masked = x.clone()
    masked[:, 16:] = 0
    short = codec.codes(masked)[:, :4].contiguous()
    long = codec.codes(x)
    require(torch.equal(short, long[:, :4]), "Evidence crossed the prefix split")
    costs, local = [], []
    for v in vectors:
        vector_to_parameters(v, net.parameters())
        guess = codec.paint(short[:, -1:]+net.ahead_block(short))
        err = (guess-x[:, 16:].float()/255.).square()
        costs.append(err.mean((1, 2, 3)))
        local.append(patch_error(err))
    scores = torch.stack(costs, 1)
    grid = torch.stack(local, 1)
    whole, hard = routing(scores, grid)
    images = []
    for v in vectors:
        vector_to_parameters(v, net.parameters())
        images.append(byte(codec.paint(long[:, -1:]+net.ahead_block(long))[:, 7]))
    first, second = images
    decision = whole.cpu().numpy()
    choice = hard.cpu().numpy()
    return dict(T8=first, T10=second, hard=choice, whole=decision,
                scores=scores.cpu().numpy(), grid=grid.cpu().numpy(),
                Whole=np.where(decision[:, None, None], second, first),
                Hard=np.where(choice.repeat(8, 1).repeat(8, 2), second, first))


def wait_file(path):
    """Concurrent runs may read a finished arm while the next one trains."""
    if os.environ.get("PATCHLEARN_FOLLOW") != "1":
        return
    deadline = time.monotonic()+900
    while not path.exists():
        require(time.monotonic() < deadline, f"Timed out waiting for {path}")
        time.sleep(1)
    time.sleep(.1)


@torch.inference_mode()
def evaluate(out, vision, bank, reference):
    torch.use_deterministic_algorithms(True)
    codec, net = initial(vision, "cuda")
    seeds = [M.parent(bank, i) for i in IDS]
    for world, number in M.PARENTS.items():
        control = reference/world
        base = out/world
        wait_file(base/"Uniform"/"info.json")
        require((control/"inputs.json").read_bytes() == (base/"inputs.json").read_bytes(),
                "Training streams differ")
        inputs = json.loads((base/"inputs.json").read_text())
        ref = control/"g4"
        histories = torch.from_numpy(M.READERS[world].cases()[0]).cuda().split(64)
        for arm in ARMS:
            folder = base/arm
            wait_file(folder/"info.json")
            info = json.loads((folder/"info.json").read_text())
            require(info["arm"] == arm and info["world"] == world and info["ticks"] == list(M.TICKS)
                    and info["frames"] == inputs["sha256"]
                    and info["parents"] == [s[0] for s in seeds], "Changed setup")
            for tick in M.TICKS:
                saved = np.load(folder/f"weights_{tick}.npy", allow_pickle=False)
                record = info["saves"][str(tick)]
                require(saved.shape == (2, 2699200) and saved.dtype == np.float32
                        and record["steps"] == M.updates(tick) and np.isfinite(saved).all()
                        and record["sha256"] == [hashlib.sha256(v).hexdigest() for v in saved],
                        "Wrong weight snapshot")
                if tick == 0:
                    require(record["sha256"] == info["parents"], "Unexpected initialization")
                vectors = torch.from_numpy(saved).cuda()
                chunks = [batch(codec, net, vectors, x) for x in histories]
                data = {k: np.concatenate([part[k] for part in chunks]) for k in chunks[0]}
                if tick == 0:
                    for i, (_, _, path) in zip(IDS, seeds, strict=True):
                        with np.load(path, allow_pickle=False) as source:
                            np.testing.assert_array_equal(source[world+"_pixels"], data[f"T{i}"],
                                                          strict=True)
                            np.testing.assert_array_equal(source[world+"_loss"],
                                                          data["scores"][:, IDS.index(i)], strict=True)
                if arm == "Uniform":
                    np.testing.assert_array_equal(saved[IDS.index(number)],
                                                  np.load(ref/f"weights_{tick}.npy"), strict=True)
                    expected = np.load(ref/f"forecast_{tick}.npy", mmap_mode="r")[:, 7]
                    np.testing.assert_array_equal(data[f"T{number}"], expected, strict=True)
                archive(folder/f"forecast_{tick}.npz", **data)
                print(world, arm, tick, "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "bank", "reference"):
        parser.add_argument("--"+name, type=Path, required=True)
    evaluate(**vars(parser.parse_args()))
