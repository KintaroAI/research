"""Task 00457. Ordinary feedback on the frozen two-pass checkpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from cmdtexture import ARMS, N, SAVES, SIGMAS, repeat
from correction_model import check_base
from flatstrip import CONTROL
from manyblocks import SAVES as CHECKPOINTS
import printed_train
from priming_audit import require
from ratecontrol_check import manifest, verified
import shared_vision
from stream_live import save


def load(out, tick=CHECKPOINTS[-1], device="cpu"):
    return load_checkpoint(out/"Twice", "Twice", tick, device)


def load_checkpoint(folder, arm, tick, device):
    require(tick in CHECKPOINTS, "Unknown vision checkpoint")
    model = printed_train.vision("cpu")
    data = torch.load(folder/f"vision_{tick}.pt", map_location="cpu", weights_only=True)
    state = data.pop("state")
    require(data == dict(arm=arm, tick=tick, source=shared_vision.SHA256, model=model.cfg),
            "Unexpected vision checkpoint")
    model.load_state_dict(state)
    require(all(torch.isfinite(p).all() for p in model.parameters()), "Nonfinite weights")
    return model.eval().requires_grad_(False).to(device)


@torch.inference_mode()
def evaluate(out, control):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    with np.load(verified(out, manifest(control, CONTROL), "samples.npz"), allow_pickle=False) as f:
        data = dict(f)
    model = load(out, device="cuda")
    frozen_loop(out, data, model)


@torch.inference_mode()
def frozen_loop(out, data, model):
    """Use ordinary rounded feedback on every pass for all six starting conditions."""
    frozen = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    check_base(model, frozen)
    (out/"frames").mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        pending = []
        for arm in ARMS:
            for sigma in SIGMAS:
                frames, trace = repeat(model, data, arm, sigma, feedback=None)
                check_base(model, frozen)
                require(trace["exact_frames"].shape == (1000, N), "Incomplete feedback history")
                name = f"{arm}_{sigma}"
                pending.append(pool.submit(save, out/f"trace_{name}.npz", trace))
                for step in SAVES:
                    path = out/"frames"/f"{name}_{step}.npz"
                    pending.append(pool.submit(save, path, dict(frames=frames[step])))
                while len(pending) > 6:
                    pending.pop(0).result()
        for job in pending:
            job.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "control"):
        parser.add_argument("--"+key, type=Path, required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        evaluate(**vars(parser.parse_args()))
