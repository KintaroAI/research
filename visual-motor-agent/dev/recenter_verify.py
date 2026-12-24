"""Task 00428. Reconstruct the calibration pool and each frozen L6 row independently."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from cursor_check import array, require
import movecheck_features as audit
from ratecontrol_check import manifest, verified
import shared_vision
import square_check

PROBE = "7fd930ba52a12421e92f2414ddb93a120ba5342222a92f28bd463a4371bc8b62"
ARMS = ("Ordinary", "Slow", "Random", "Thirty")
TICKS = (100000, 100032, 100500, 110000, 300000)


def calibration(excluded):
    """Enumerate the ordered board IDs left after excluding both probe splits."""
    array(excluded, (408, 2), np.int16, "vm412 pairs")
    require(((0 <= excluded) & (excluded < 36)).all(), "Invalid cell")
    keys = 36*excluded[:, 0]+excluded[:, 1]
    remaining = np.setdiff1d(np.arange(36*36), np.r_[keys, 37*np.arange(36)])
    require(len(remaining) == 852, "Repeated or aligned excluded pair")
    return np.column_stack(np.divmod(remaining, 36)).astype(np.int16)


def codes(codec, images, device):
    """All 24 observations repeat the same board. Encode six clips per history."""
    batches = []
    for part in torch.from_numpy(images).split(64):
        n = len(part)
        x = part[:, None].repeat(1, 24, 1, 1).to(device)
        z = codec.eye(x.reshape(n*6, 4, 64, 64).float()/255)
        batches.append(z.reshape(n, 6, 64, 4, 4))
    return batches


def features(vector, batches):
    weights = audit.unpack(vector)
    result = np.concatenate([audit.predict(weights, z)[0]["L6"].cpu().numpy() for z in batches])
    require(np.isfinite(result).all(), "Nonfinite L6")
    return result


def snapshot(parent, files, arm, tick, digest):
    vector = np.load(verified(parent, files, f"{arm}/weights/{tick}.npy"), allow_pickle=False)
    array(vector, (2699200,), np.float32, "vm411 weights")
    state = json.loads(verified(parent, files, f"{arm}/state_{tick}.json").read_text())
    require(state == dict(tick=tick, steps=tick, sha256=digest) and np.isfinite(vector).all()
            and hashlib.sha256(vector).hexdigest() == digest, "Different vm411 checkpoint")
    return vector


@torch.inference_mode()
def run(out, probe, parent, vision):
    torch.use_deterministic_algorithms(True)
    files, previous = manifest(parent, audit.PARENT), manifest(probe, PROBE)
    with np.load(verified(probe, previous, "boards.npz"), allow_pickle=False) as boards:
        pairs = calibration(boards["pairs"])
    audit.compare(out/"calibration.npz", dict(pairs=pairs))
    original = json.loads(verified(probe, previous, "capture.json").read_text())
    device = torch.cuda.get_device_name(0)
    predictors = {f"{a}_{t}": original["predictors"][f"{a}_{t}"] for a in ARMS for t in TICKS}
    record = dict(source=audit.PARENT, probe=PROBE, vision=shared_vision.SHA256, device=device,
                  torch=str(torch.__version__), cuda=torch.version.cuda, predictors=predictors)
    require("3090" in device and device == original["device"] and
            json.loads((out/"capture.json").read_text()) == record, "Wrong capture metadata")
    folder = out/"features"
    require({p.stem for p in folder.glob("*.npz")} == set(predictors), "Different snapshot list")
    codec = shared_vision.load("cuda", folder=vision)
    require(not codec.training and not any(p.requires_grad for p in codec.parameters()),
            "Unfrozen vision")
    batches = codes(codec, square_check.render()[tuple(pairs.T)], "cuda")
    for arm in ARMS:
        for tick in TICKS:
            name = f"{arm}_{tick}"
            vector = snapshot(parent, files, arm, tick, predictors[name])
            expected = features(torch.from_numpy(vector).cuda(), batches)
            audit.compare(folder/f"{name}.npz", dict(L6=expected))
            print(name, "matched 852 independent L6 rows", flush=True)
    print("Verified", len(predictors), "snapshots on", device, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "probe", "parent", "vision"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(**vars(parser.parse_args()))
