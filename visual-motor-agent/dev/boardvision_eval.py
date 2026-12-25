"""Task 00452. Frozen visual round trips on identical clean and corrupted boards."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
import torch

from boardvision import ARMS, SAVES, SIGMAS
import printed_train
from priming_audit import require
import shared_vision
from stream_live import save


def load(out, arm="Denoise", tick=SAVES[-1], device="cpu"):
    """Load only a board-specific encoder/decoder. Existing predictors use shared_vision."""
    require(arm in ARMS and tick in SAVES, "Unknown board-specific checkpoint")
    model = printed_train.vision("cpu")
    data = torch.load(out/arm/f"vision_{tick}.pt", map_location="cpu", weights_only=True)
    state = data.pop("state")
    require(data == dict(arm=arm, tick=tick, source=shared_vision.SHA256, model=model.cfg),
            "Incompatible board-specific checkpoint")
    model.load_state_dict(state)
    require(all(torch.isfinite(p).all() for p in model.parameters()), "Invalid visual weights")
    return model.eval().requires_grad_(False).to(device)


def reconstruct(codec, frames):
    require(frames.dtype == torch.uint8 and frames.shape[1:] == (4, 64, 64), "Invalid clip")
    outputs = []
    for batch in frames.split(64):
        codes = codec.codes(batch)
        require(codes.shape[1:] == (1, 64, 4, 4), "Visual representation changed")
        outputs.append(codec.paint(codes))
    images = torch.cat(outputs)
    require(images.shape == frames.shape and torch.isfinite(images).all().item(), "Invalid decoded images")
    return (255*images).round().clamp(0, 255).byte().cpu().numpy()


@torch.inference_mode()
def evaluate(out, vision, follow=False):
    torch.use_deterministic_algorithms(True)
    folder = out/"recon"
    folder.mkdir(exist_ok=True)
    with np.load(out/"samples.npz", allow_pickle=False) as data:
        inputs = {s: torch.from_numpy(data[f"input_{s}"]).cuda() for s in SIGMAS}
    pending = []
    with ThreadPoolExecutor(3) as pool:
        for arm, tick in [("Shared", 0)]+[(a, t) for a in ARMS for t in SAVES]:
            if arm == "Shared":
                model = shared_vision.load("cuda", folder=vision)
            else:
                if follow:
                    deadline = time.monotonic()+600
                    while not (out/arm/f"vision_{tick}.pt").exists():
                        require(time.monotonic() < deadline, "Missing checkpoint")
                        time.sleep(1)
                model = load(out, arm, tick, "cuda")
            require(not model.training and not any(p.requires_grad for p in model.parameters()),
                    "Frozen evaluation only")
            for sigma, x in inputs.items():
                frames = reconstruct(model, x)
                path = folder/f"{arm}_{tick}_{sigma}.npz"
                pending.append(pool.submit(save, path, dict(frames=frames)))
                if len(pending) >= 6:
                    pending.pop(0).result()
            print(arm, tick, "decoded all four input conditions")
        for task in pending:
            task.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--follow", action="store_true")
    evaluate(**vars(parser.parse_args()))
