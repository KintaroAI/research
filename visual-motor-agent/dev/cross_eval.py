"""Frozen forecasts for the paired tasks. Future observations enter only the optical control."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import cross_data as C
from folio_train import initial
from shift_eval import forecasts, store
from shift_train import M, checkpoint


@torch.inference_mode()
def motion(codec, predictor, frames, device="cuda"):
    length = 8 if predictor is None else 24
    if frames.dtype != np.uint8 or frames.shape != (1024, length, 64, 64):
        raise ValueError("Expected a full set of open recordings")
    pixels = np.empty((1024, 8, 64, 64), np.uint8)
    for i in range(0, len(frames), 64):
        z = codec.codes(torch.from_numpy(frames[i:i+64]).to(device))
        if predictor is not None:
            z = z[:, -1:] + predictor.ahead_block(z)
        rendered = codec.paint(z)
        if not torch.isfinite(rendered).all():
            raise ValueError("Invalid forecasts")
        pixels[i:i+64] = (rendered*255).round().clamp_(0, 255).byte().cpu().numpy()
    return dict(pixels=pixels)


def evaluate(out, vision, verify, arm):
    folder = out/arm
    info = json.loads((folder/"info.json").read_text())
    codec, predictor = initial(vision, "cuda")
    for name in info["tests"]:
        if name == "Discs":
            from cross_discs import cases
            history, future = cases()
            render = motion
        else:
            test = C.exam(name)
            history, future = test["history"], test["future"]
            def render(model, net, ids):
                return forecasts(model, net, "Pixels", ids)
        store(folder/f"{name}_optical.npz", render(codec, None, future), verify)
        for t in info["saves"]:
            state = checkpoint(folder, t, "Pixels")
            M.bind(state["weights"].cuda(), predictor.parameters())
            store(folder/f"{name}_forecast_{t}.npz", render(codec, predictor, history), verify)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--vision", type=Path, required=True)
    p.add_argument("--arm", help="Single arm folder directly under --out")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.arm is not None and not args.arm.isalnum():
        p.error("Expected one alphanumeric arm name")
    torch.use_deterministic_algorithms(True)
    for arm in ([args.arm] if args.arm else ["Solo","Run"]):
        evaluate(args.out,args.vision,args.verify,arm)
