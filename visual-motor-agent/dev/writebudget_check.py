"""Task 00420. Verify random 30% training and its paired 10% draws from vm-00404."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import ratecontrol_check as R
from ratecontrol_check import prior, require

CONTROL = "9ff5349f9ae8cdf437982ec61828e955ca2e9e99268b5423a6ced2c5407c0765"
K = 809_760


def metadata(folder, control, files, codec, device):
    reference = json.loads(R.verified(control, files, "Random/info.json").read_text())
    info = json.loads((folder/"info.json").read_text())
    require(reference["arm"] == "Random" and reference["k"] == R.K, "Wrong control arm")
    require(info == dict(reference, arm="Thirty", k=K), "Changed more than the update budget")
    for field, value in dict(seed=41801, initial=R.INITIAL[0], model=codec.cfg, lr=3.e-5,
                             steps=list(R.SAVES), width=R.WIDTH, pilot=R.PILOT, million=R.MILLION,
                             frames_sha256=R.FRAMES, base_sha256=prior.shared_vision.SHA256).items():
        require(info[field] == value, f"Incorrect training metadata: {field}")
    if device.type == "cuda":
        require("3090" in info["device"] and info["device"] == torch.cuda.get_device_name(device),
                "Expected 3090 training and verification")
    for path, pattern, expected in (
            (folder, "state_*.json", {f"state_{t}.json" for t in R.SAVES}),
            (folder/"clocks", "*.npz", {f"{t}.npz" for t in R.SAVES}),
            (folder/"masks", "*.npy", {f"{t}.npy" for t in R.SAVES if t}),
            (folder/"optimizer", "*.npz", {f"{t}.npz" for t in R.AUDIT})):
        require({p.name for p in path.glob(pattern)} == expected, f"Wrong schedule in {path}")


def traces(folder, control, files):
    R.verified(control, files, "Random/trace.npz")
    with patch.object(prior, "END", R.END):
        small = prior.trace(control/"Random", "Random", R.K)
        large = prior.trace(folder, "Random", K)
    R.exact(large["losses"][0], small["losses"][0], "initial loss")
    # A position admitted to the smaller set and skipped by the larger one
    # would have to lie at a common tied boundary of the two rankings.
    require((small["skipped_max"] >= large["chosen_min"]).all(), "Inverted cutoffs")
    ties = small["chosen_min"] == large["skipped_max"]
    strict = ~(ties[1:] | ties[:-1])
    require((small["overlap"][1:][strict] <= large["overlap"][1:][strict]).all(),
            "Fewer repeated positions in the containing mask")
    return small, large, ties


def control_state(control, files, tick, rng, large):
    """Read the recorded 10% mask and clock vector for either kind of save."""
    def source(name):
        return R.verified(control, files, f"Random/{name}")

    saved = 0 if tick == 31 else tick
    row = None
    if saved in R.SAVES:
        state = json.loads(source(f"state_{saved}.json").read_text())
        require(state["tick"] == saved and state["steps"] == tick-31, "Control tick mismatch")
        if saved:
            packed = np.load(source(f"masks/{saved}.npy"), allow_pickle=False)
            require(hashlib.sha256(packed).hexdigest() == state["mask"], "Wrong control mask")
            mask = prior.unpack(packed)
        else:
            require(state["mask"] is None and state["weights"] == R.INITIAL[0], "Wrong P1")
            mask = np.zeros(R.WIDTH, bool)
        with np.load(source(f"clocks/{saved}.npz"), allow_pickle=False) as f:
            row = dict(mask=mask, steps=prior.array(f["steps"], (R.WIDTH,), np.int32, "clocks"))
    if tick in R.AUDIT:
        with np.load(source(f"optimizer/{tick}.npz"), allow_pickle=False) as f:
            R.exact(f["rng"], rng, f"control RNG at {tick}")
            opt = dict(mask=prior.unpack(f["mask"]),
                       steps=prior.array(f["steps"], (R.WIDTH,), np.int32, "optimizer clocks"))
            if row is not None:
                for key in opt:
                    R.exact(opt[key], row[key], f"control {key} at {tick}")
            if tick == 32:
                # Before the first update both predictors and all gradients are identical.
                common = large["mask"] & opt["mask"]
                for field in ("weights", "m", "v"):
                    R.exact(large[field][common], f[field][common], f"common first {field}")
            row = opt
    return row


def rerank(scores, mask):
    """Compare exact membership. Count alternative choices only at a tied cutoff."""
    values, indices = scores.topk(int(mask.sum()), sorted=False)
    expected = np.zeros(mask.shape, bool)
    expected[indices.cpu().numpy()] = True
    diff = expected != mask
    if not diff.any():
        return 0
    require((scores.cpu().numpy()[diff] == values.min().item()).all(), "Non-tied draw differs")
    return int(diff.sum()//2)


def nested(small, large, values, device):
    """Both stored masks must be the indicated sizes and use the identical random field."""
    require(small.sum() == R.K and large.sum() == K, "Wrong paired mask sizes")
    scores = torch.from_numpy(values).to(device)
    changes = rerank(scores, small), rerank(scores, large)
    missing = small & ~large
    if missing.any():
        cutoff = values[small].min()
        require((values[missing] == cutoff).all() and cutoff == values[large].min(),
                "Non-nested masks away from the cutoff")
    return int(missing.sum()), *changes


def replay(tick, before, after, trace, frames, codec, net):
    device = next(net.parameters()).device
    clip = torch.from_numpy(frames[tick-32:tick].copy()).unsqueeze(0).to(device)
    weights = torch.from_numpy(before["weights"]).to(device)
    losses, gradient = prior.gradient(codec, net, weights, clip)
    j = tick-32
    R.exact(losses, trace["losses"][j], f"loss at {tick}")
    prior.selection("Random", before, after, gradient, device, trace["chosen_min"][j],
                    trace["skipped_max"][j])
    errors = R.adam(before, after, gradient, 3.e-5)
    print("Thirty", tick, "matched losses, draw, clocks and idle values. Max absolute errors",
          errors, flush=True)


def audit(folder, control, frames, codec, net):
    files = R.manifest(control, CONTROL)
    device = next(net.parameters()).device
    metadata(folder, control, files, codec, device)
    small_trace, trace, ties = traces(folder, control, files)
    previous = prior_small = last_opt = None
    old_tick = 31
    seen = set()
    draws = 0
    totals = np.zeros(3, np.int64)
    for tick, rng, values in R.selections("Random", device):
        saved = 0 if tick == 31 else tick
        row = None
        if saved in R.SAVES:
            # Thirty always has its own history. Only the control has a vm-00403 prefix.
            row = R.checkpoint(folder, saved, None, None)
            seen.add(hashlib.sha256(row["weights"]).hexdigest())
        if tick in R.AUDIT:
            opt = prior.optimizer(folder, tick)
            R.exact(opt["rng"], rng, f"Thirty RNG at {tick}")
            if row is not None:
                for key in row:
                    R.exact(row[key], opt[key], f"checkpoint {tick}/{key}")
            if last_opt is not None:
                idle = opt["steps"] == last_opt["steps"]
                prior.unchanged(last_opt, opt, idle, ("weights", "m", "v"))
            if tick in R.REPLAY:
                replay(tick, last_opt, opt, trace, frames, codec, net)
            last_opt = row = opt
        small = control_state(control, files, tick, rng, row)
        R.history(tick, row, K, values, trace)
        R.history(tick, small, R.K, values, small_trace)
        if tick > 31:
            diff = nested(small["mask"], row["mask"], values, device)
            draws += 1
            totals += diff
            if any(diff):
                print(tick, "tied positions omitted from 30%, reranked 10%, reranked 30%", diff)
            span = slice(old_tick-31, tick-31)
            prior.interval(previous, row, trace["overlap"][span])
            # Each coordinate chosen by the 10% arm should have been chosen
            # at least as often by the 30% arm, even between the saved masks.
            extra = (row["steps"]-previous["steps"])-(small["steps"]-prior_small["steps"])
            require(extra.min() >= -int(ties[span].sum()), f"Non-nested clock increments at {tick}")
        previous, prior_small, old_tick = row, small, tick
    require({p.stem for p in (folder/"weights").glob("*.npy")} == seen, "Wrong weight inventory")
    print("Verified", R.END-31, "trace rows,", len(R.SAVES), "saves,", len(R.AUDIT),
          "optimizer snapshots and", draws, "paired draws including optimizer-only saves.")
    print("Common cutoff ties across trace", int(ties.sum()), "missing 10% positions at saves",
          int(totals[0]), "tied replacements on reranking 10% and 30%", totals[1:].tolist())
    steps = previous["steps"]
    print("Thirty final int32 clocks min/max/total", steps.min(), steps.max(),
          steps.sum(dtype=np.int64), flush=True)
    return draws, totals.tolist()


def run(out, vision, pilot, million, control):
    frames, _ = R.sources(million, pilot)
    codec = prior.shared_vision.load("cuda", folder=vision)
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    net = prior.latent_wm.Model(codec.cfg).predictor.eval().cuda()
    require(sum(p.numel() for p in net.parameters()) == R.WIDTH, "Wrong predictor width")
    audit(out/"Thirty", control, frames, codec, net)
    prior.check_base(codec, frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "pilot", "million", "control"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(**vars(args))
