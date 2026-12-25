"""Verify training and the first 64 clips of each vm444 feedback trajectory on GPU."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from movingboard_eval import DISPLAYS, SAVES, SIGMAS, repeat, samples
from movingboard_train import FIRST_NOISE, Training, selection, stream_for
from priming_audit import require
import shared_vision
from twopass_eval import load_checkpoint


def updates(out, vision, setup):
    stream = stream_for(out)
    trainer = Training(shared_vision.load("cuda", folder=vision), True, setup)
    rng = torch.Generator(device="cuda").manual_seed(FIRST_NOISE)
    folder = out/"Moving"
    reference = np.load(folder/"terms.npy", allow_pickle=False)
    terms = torch.empty((500, trainer.passes), device="cuda")
    for i in range(500):
        terms[i].copy_(trainer.step(*stream.batch(i, "Denoise", rng)))
    np.testing.assert_array_equal(terms.cpu().numpy(), reference[:500], strict=True)
    sample = load_checkpoint(folder, "Moving", 500, "cuda")
    for k, v in sample.state_dict().items():
        torch.testing.assert_close(v, trainer.model.state_dict()[k], rtol=0, atol=0)
    print("Matched every training loss and parameter through update 500.")


@torch.inference_mode()
def replay(out, static, name, setup):
    folder = out/name
    source, arm = (static/setup, setup) if name == "Static" else (folder, name)
    model = load_checkpoint(source, arm, 40000, "cuda")
    batch = {k: v[:64] for k, v in samples(out).items()}
    for display in DISPLAYS:
        for sigma in SIGMAS:
            frames, t = repeat(model, batch, display, sigma, "cuda")
            key = f"{display}_{sigma}"
            with np.load(folder/f"trace_{key}.npz", allow_pickle=False) as f:
                require(set(t) == set(f.files), "Missing trace fields")
                for k, v in t.items():
                    np.testing.assert_array_equal(v, f[k][:, :64], strict=True)
            for step in SAVES:
                with np.load(folder/"frames"/f"{key}_{step}.npz", allow_pickle=False) as f:
                    np.testing.assert_array_equal(frames[step], f["frames"][:64], strict=True)
    print(name, "matched metrics for 256 clips × 1,000 passes and every saved snapshot.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "static", "vision"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    info = selection(args.static)
    require(info == json.loads((args.out/"selection.json").read_text()), "Changing the reference")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.cuda.stream(torch.cuda.Stream()):
        updates(args.out, args.vision, info["winner"])
        for model in ("Static", "Moving"):
            replay(args.out, args.static, model, info["winner"])
