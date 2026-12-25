"""Task 00456. Feed back one predicted brightness per command square and frame."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from cmdtexture import ARMS, N, PARENT, SAVES, SIGMAS, repeat
from correction_model import check_base
from manyblocks_eval import load
from priming_audit import require
from ratecontrol_check import manifest, verified
from stream_live import save


CONTROL = "696ce9ad6e8389747822949f02b03733c9233bbc2bffcda2eca4417f3ba7b694"


def flatten_squares(raw):
    """Preserve every pixel outside the five separate 8×8 command patches."""
    require(raw.dtype == torch.uint8 and raw.shape[1:] == (4, 64, 64), "Invalid decoded clip")
    source = raw.clone()
    squares = source[:, :, 4:12, 8:56].unfold(-1, 8, 10)  # batch, frame, y, square, x
    levels = squares.float().mean((2, 4), keepdim=True).round().byte()
    squares.copy_(levels)
    return source


def prepare(out, control):
    out.mkdir(exist_ok=True, parents=True)
    path = verified(control, manifest(control, CONTROL), "samples.npz")
    with np.load(path, allow_pickle=False) as data:
        save(out/"samples.npz", dict(data))
    print("Prepared the same", N, "layouts in six conditions from vm-00440")


@torch.inference_mode()
def evaluate(out, parent, control):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    baseline = manifest(control, CONTROL)
    with np.load(verified(out, baseline, "samples.npz"), allow_pickle=False) as f:
        data = dict(f)
    verified(parent, manifest(parent, PARENT), "Once/vision_40000.pt")
    model = load(parent, device="cuda")
    frozen = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    check_base(model, frozen)
    for folder in ("frames", "feed"):
        (out/folder).mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        pending = []
        for arm in ARMS:
            for sigma in SIGMAS:
                frames, trace = repeat(model, data, arm, sigma, feedback=flatten_squares)
                check_base(model, frozen)
                require(trace["exact_frames"].shape == (1000, N), "Incomplete trace")
                name = f"{arm}_{sigma}"
                path = verified(control, baseline, f"frames/{name}_1.npz")
                with np.load(path, allow_pickle=False) as ref:
                    np.testing.assert_array_equal(frames[1], ref["frames"], strict=True)
                print(name, "matched the unmodified first pass")
                pending.append(pool.submit(save, out/f"trace_{name}.npz", trace))
                for step in SAVES:
                    raw = frames[step]
                    # Recreate the next input from the raw snapshot with the same
                    # deterministic transform. Step 1,000 is for inspection only.
                    feed = flatten_squares(torch.from_numpy(raw)).numpy()
                    for folder, x in (("frames", raw), ("feed", feed)):
                        path = out/folder/f"{name}_{step}.npz"
                        pending.append(pool.submit(save, path, dict(frames=x)))
                    while len(pending) > 6:
                        pending.pop(0).result()
        for job in pending:
            job.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("prepare", "loop"))
    for key in ("out", "control", "parent"):
        parser.add_argument("--"+key, type=Path, required=(key != "parent"))
    args = parser.parse_args()
    if args.task == "prepare":
        prepare(args.out, args.control)
    else:
        require(args.parent is not None, "Pass --parent for frozen weights")
        with torch.cuda.stream(torch.cuda.Stream()):
            evaluate(args.out, args.parent, args.control)
