"""Task 00454. Matched one-pass and repeated reconstructions of multi-obstacle boards."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
import torch

import boardvision_eval as prior
from boardvision_scores import COMMANDS
from correction_model import check_base
from manyblocks import ARMS, LOOP, SAVES, SIGMAS
import printed_train
from priming_audit import require
from ratecontrol_check import manifest, verified
import shared_vision
from stream_live import save
import visionloop as feedback


class ManyReadout(feedback.Readout):
    def __init__(self, target, starts, actions):
        super().__init__(target, starts[:, :3], actions)
        cells = torch.arange(36, device=target.device)
        self.layout[:, 2] = (starts[:, 2:, None] == cells).any(1)


def load(out, arm="Once", tick=SAVES[-1], device="cpu"):
    require(arm in ARMS and tick in SAVES, "Unknown checkpoint")
    model = printed_train.vision("cpu")
    data = torch.load(out/arm/f"vision_{tick}.pt", map_location="cpu", weights_only=True)
    state = data.pop("state")
    require(data == dict(arm=arm, tick=tick, source=shared_vision.SHA256, model=model.cfg),
            "Incompatible board-specific checkpoint")
    model.load_state_dict(state)
    require(all(torch.isfinite(p).all() for p in model.parameters()), "Nonfinite weights")
    return model.eval().requires_grad_(False).to(device)


def repeated(codec, inputs, target, starts, actions, first):
    snapshots, records = [], []
    begin = time.monotonic()
    for lo in range(0, len(target), 64):
        sl = slice(lo, lo+64)
        batch = ManyReadout(*(torch.from_numpy(x[sl]).cuda() for x in (target, starts, actions)))
        frames, trace = feedback.loop(codec, inputs[sl], batch, saves=(1, *LOOP))
        snapshots.append(frames)
        records.append(trace)
        if len(records) % 5 == 0:
            print("Completed", min(lo+64, len(target)), "clips in", round(time.monotonic()-begin, 2), "s")
    with np.load(first, allow_pickle=False) as ref:
        np.testing.assert_array_equal(np.concatenate([s[1] for s in snapshots]), ref["frames"], strict=True)
    print("Matched first-pass pixels", first.name)
    return ({k: np.concatenate([s[k] for s in snapshots]) for k in LOOP},
            {k: np.concatenate([r[k] for r in records], axis=1) for k in records[0]})


@torch.inference_mode()
def evaluate(out, parent, task):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    verified(parent, manifest(parent, feedback.PARENT), "Denoise/vision_20000.pt")
    with np.load(out/"samples.npz", allow_pickle=False) as data:
        target, starts, actions = data["target"], data["starts"], data["actions"]
        require(len(target) == 1584 and np.array_equal(data["input_0"], target), "Unexpected probes")
        require(np.isin(actions, [*COMMANDS, b"?"]).all(), "Unknown action")
        ids = np.where(actions == b"?", -1, (actions[:, None] == COMMANDS).argmax(1))
        sigmas = (0, 25) if task == "loop" else SIGMAS
        inputs = {s: torch.from_numpy(data[f"input_{s}"]).cuda() for s in sigmas}
    ticks = SAVES[-1:] if task == "loop" else SAVES
    (out/("loop" if task == "loop" else "recon")).mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        pending = []
        for arm, tick in [("Prior", 0)]+[(a, t) for a in ARMS for t in ticks]:
            codec = prior.load(parent, device="cuda") if arm == "Prior" else load(out, arm, tick, "cuda")
            require(not codec.training and not any(p.requires_grad for p in codec.parameters()), "Frozen only")
            fixed = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
            for sigma, batch in inputs.items():
                print(task, arm, tick, "sigma", sigma)
                path = out/"recon"/f"{arm}_{tick}_{sigma}.npz"
                if task == "loop":
                    snapshots, trace = repeated(codec, batch, target, starts, ids, path)
                    pending.append(pool.submit(save, out/f"trace_{arm}_{sigma}.npz", trace))
                    for i, frames in snapshots.items():
                        dest = out/"loop"/f"{arm}_{sigma}_{i}.npz"
                        pending.append(pool.submit(save, dest, dict(frames=frames)))
                else:
                    pending.append(pool.submit(save, path, dict(frames=prior.reconstruct(codec, batch))))
                while len(pending) >= 6:
                    pending.pop(0).result()
            check_base(codec, fixed)
        for job in pending:
            job.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("eval", "loop"))
    for name in ("out", "parent"):
        parser.add_argument("--"+name, type=Path, required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        evaluate(**vars(parser.parse_args()))
