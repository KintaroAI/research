"""Task 00418. Recompute saved gradients and check per-coordinate Adam histories."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from correction_model import check_base
import latent_wm
from longthird_inputs import PREFIX, verify_previous
import shared_vision
from tencontest_check import require
from thirdworld_check import INITIAL

END, WIDTH, K, SEED = 60_000, 2_699_200, 269_920, 41801
ARMS = ("Dense", "Top", "Random")
SAVES = (0, 2000, 4000, 4500, *range(6000, END+1, 2000))
REPLAY = (32, 4001, 44001, 58001)
AUDIT = tuple(sorted({END, *REPLAY, *(t-1 for t in REPLAY)}))


def inputs(previous):
    files = verify_previous(previous)
    for name in ("stream/frames.npy", "stream/inputs.json", "Mixed/state_0.json"):
        with (previous/name).open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == files[name], name)
    state = json.loads((previous/"Mixed/state_0.json").read_text())
    meta = json.loads((previous/"stream/inputs.json").read_text())
    frames = np.load(previous/"stream/frames.npy", mmap_mode="r", allow_pickle=False)
    require(state["weights"][0] == INITIAL[0] and frames.dtype == np.uint8
            and frames.shape == (END, 64, 64) and meta["order"] == ["Discs", "A", "Breakout"]
            and meta["visits"] == 30 and meta["visit_ticks"] == 2000
            and hashlib.sha256(frames).hexdigest() == meta["sha256"] == PREFIX,
            "Wrong P1 or vm-00401 stream")
    return frames


def array(x, shape, dtype, name):
    require(x.dtype == dtype and x.shape == shape, f"Wrong {name} layout")
    if dtype == np.float32:
        require(np.isfinite(x).all(), f"Nonfinite {name}")
    return x


def unpack(packed):
    return np.unpackbits(array(packed, (WIDTH//8,), np.uint8, "mask")).astype(bool)


def trace(folder, arm, budget):
    with np.load(folder/"trace.npz", allow_pickle=False) as data:
        rows = dict(data)
    n = END-31
    losses = array(rows["losses"], (n, 2), np.float32, "losses")
    counts = array(rows["counts"], (n,), np.int32, "counts")
    overlap = array(rows["overlap"], (n,), np.int32, "overlap")
    low = array(rows["chosen_min"], (n,), np.float32, "chosen minimum")
    high = array(rows["skipped_max"], (n,), np.float32, "skipped maximum")
    require(losses.min() >= 0 and (counts == budget).all(), "Invalid loss or mask budget")
    require(overlap[0] == 0 and 0 <= overlap.min() <= overlap.max() <= budget, "Invalid overlap")
    require((low >= high).all() and high.min() >= 0, "Invalid selection boundary")
    if arm == "Dense":
        require((overlap[1:] == WIDTH).all() and not low.any() and not high.any(), "Dense trace")
    if arm == "Random":
        require(low.max() < 1., "Invalid random score")
    return rows


def checkpoint(folder, tick):
    meta = json.loads((folder/f"state_{tick}.json").read_text())
    key = meta["weights"]
    require(meta["tick"] == tick and meta["steps"] == max(0, tick-31), "Wrong checkpoint tick")
    w = np.load(folder/"weights"/f"{key}.npy", mmap_mode="r", allow_pickle=False)
    array(w, (WIDTH,), np.float32, "weights")
    require(hashlib.sha256(w).hexdigest() == key, "Damaged weight vector")
    clocks = np.load(folder/"clocks"/f"{tick}.npy", allow_pickle=False)
    array(clocks, (WIDTH,), np.uint16, "clocks")
    if tick:
        packed = np.load(folder/"masks"/f"{tick}.npy", allow_pickle=False)
        require(hashlib.sha256(packed).hexdigest() == meta["mask"], "Damaged packed mask")
        mask = unpack(packed)
    else:
        require(key == INITIAL[0] and meta["mask"] is None, "Wrong initial predictor")
        mask = np.zeros(WIDTH, bool)
    return dict(weights=w, steps=clocks.astype(np.int32), mask=mask)


def optimizer(folder, tick):
    with np.load(folder/"optimizer"/f"{tick}.npz", allow_pickle=False) as data:
        row = dict(data)
    for name in ("weights", "m", "v"):
        array(row[name], (WIDTH,), np.float32, name)
    steps = array(row["steps"], (WIDTH,), np.int32, "optimizer clocks")
    require(row["v"].min() >= 0 and not row["m"][steps == 0].any()
            and not row["v"][steps == 0].any(), "Invalid or premature Adam moment")
    row["mask"] = unpack(row["mask"])
    require(row["rng"].dtype == np.uint8 and row["rng"].ndim == 1, "Wrong RNG state")
    return row


def unchanged(before, after, idle, keys):
    """Even changing +0 to -0 would count as a write on an idle coordinate."""
    for key in keys:
        left, right = (row[key].view(np.uint32) for row in (before, after))
        require(not ((left != right) & idle).any(), f"Idle {key} changed")


def interval(before, after, overlap):
    """Bound total adjacent intersections from per-coordinate counts and endpoint masks."""
    n = len(overlap)
    a, b = before["mask"], after["mask"]
    selected = after["steps"]-before["steps"]
    rest = selected-b
    require(rest.min() >= 0 and rest.max() < n, "Clock increments disagree with final mask")
    unchanged(before, after, selected == 0, ("weights",))
    # For any adjacent bits, xy >= x+y-1. At least one selection starts a
    # new run if the coordinate was off, or ended on after a gap.
    lower = np.maximum(0, 2*selected+a-b-n).sum(dtype=np.int64)
    starts = (selected > 0) & (~a | (b & (selected < n)))
    upper = selected.sum(dtype=np.int64)-np.count_nonzero(starts)
    require(lower <= overlap.sum(dtype=np.int64) <= upper, "Impossible cumulative overlap")


def gradient(codec, net, weights, frames):
    """Rebuild one observed 24+8 window without the trainer or its CUDA graph."""
    vector_to_parameters(weights, net.parameters())
    history, targets = frames[:, :24], frames[:, 24:]
    z = codec.codes(history)
    predicted = z[:, -1:] + net.ahead_block(z)
    latent = (predicted-codec.codes(targets)).square().mean()
    pixel = (codec.paint(predicted)-targets.float()/255).square().mean()
    gradients = torch.autograd.grad(latent+pixel, tuple(net.parameters()))
    g = parameters_to_vector(gradients).cpu().numpy()
    require(np.isfinite(g).all(), "Nonfinite gradient")
    return torch.stack((latent, pixel)).detach().cpu().numpy(), g


def selection(arm, before, after, g, device, low, high):
    """Check the global cutoff; tied coordinates need no prescribed order."""
    keep = after["mask"]
    if arm == "Dense":
        require(keep.all(), "Incomplete Dense update")
        return
    if arm == "Random":
        generator = torch.Generator(device=device)
        generator.set_state(torch.from_numpy(before["rng"]))
        values = torch.rand(g.shape, generator=generator, device=device, dtype=torch.float32)
        require(np.array_equal(generator.get_state().numpy(), after["rng"]), "Random clock")
        scores = values.cpu().numpy()
    else:
        scores = np.abs(before["weights"]*g)
    require(scores[keep].min() == low and scores[~keep].max() == high and low >= high,
            "Selection disagrees with independent ranking")


def adam(before, after, gradient):
    """Double-precision reference, using each coordinate's own number of prior updates."""
    keep = after["mask"]
    require(np.array_equal(after["steps"]-before["steps"], keep), "Wrong individual clocks")
    unchanged(before, after, ~keep, ("weights", "m", "v"))
    n = before["steps"][keep]+1
    w, m, v = (before[field][keep].astype(np.float64) for field in ("weights", "m", "v"))
    g = gradient[keep].astype(np.float64)
    m1 = .9*m + .1*g
    v1 = .999*v + .001*g*g
    factor = 3e-5/(1.-np.power(.9, n))/(np.sqrt(v1/(1.-np.power(.999, n)))+1.e-8)
    expected = w-factor*m1
    # The sign of g can oppose m. Use the magnitudes before cancellation to
    # bound float32 roundoff in lerp and in the bias-corrected weight change.
    unit = np.finfo(np.float32).eps
    scale = .9*np.abs(m)+.1*np.abs(g)
    errors = []
    for key, ref, tolerance in (("m", m1, 5*unit*scale), ("v", v1, 5*unit*v1),
                                ("weights", expected, unit*(np.abs(expected)+16*factor*scale))):
        diff = np.abs(after[key][keep]-ref)
        require((diff <= tolerance+np.finfo(np.float32).tiny).all(), f"Wrong Adam {key}")
        errors.append(float(diff.max()))
    return errors


def replay(arm, tick, before, after, rows, frames, codec, net):
    device = next(net.parameters()).device
    window = torch.from_numpy(frames[tick-32:tick].copy()).unsqueeze(0).to(device)
    weights = torch.from_numpy(before["weights"]).to(device)
    losses, g = gradient(codec, net, weights, window)
    j = tick-32
    np.testing.assert_array_equal(losses, rows["losses"][j], strict=True)
    selection(arm, before, after, g, device, rows["chosen_min"][j], rows["skipped_max"][j])
    errors = adam(before, after, g)
    print(arm, tick, "matched loss, selection, clocks and idle positions. Max absolute errors",
          dict(zip(("m", "v", "weights"), errors, strict=True)), flush=True)


def audit(folder, arm, frames, codec, net):
    budget = WIDTH if arm == "Dense" else K
    info = json.loads((folder/"info.json").read_text())
    for key, value in dict(arm=arm, seed=SEED, initial=INITIAL[0], model=codec.cfg, lr=3e-5,
                           steps=list(SAVES), k=budget, width=WIDTH,
                           frames_sha256=PREFIX, base_sha256=shared_vision.SHA256).items():
        require(info[key] == value, f"Unexpected training metadata: {key}")
    for path, pattern, expected in (
            (folder, "state_*.json", {f"state_{t}.json" for t in SAVES}),
            (folder/"masks", "*.npy", {f"{t}.npy" for t in SAVES if t}),
            (folder/"clocks", "*.npy", {f"{t}.npy" for t in SAVES}),
            (folder/"optimizer", "*.npz", {f"{t}.npz" for t in AUDIT})):
        require({p.name for p in path.glob(pattern)} == expected, f"Wrong schedule in {path}")
    rows = trace(folder, arm, budget)
    old = last_opt = None
    previous_tick = 31
    seen = set()
    rng = torch.Generator(device=next(net.parameters()).device).manual_seed(SEED).get_state().numpy()
    for tick in sorted(set(SAVES[1:]) | set(AUDIT)):
        saved = 0 if tick == 31 else tick
        row = None
        if saved in SAVES:
            row = checkpoint(folder, saved)
            seen.add(hashlib.sha256(row["weights"]).hexdigest())
        if tick in AUDIT:
            opt = optimizer(folder, tick)
            if row is not None:
                for key in row:
                    require(row[key].tobytes() == opt[key].tobytes(), f"State mismatch {key}")
            if tick == 31 or arm != "Random":
                require(np.array_equal(opt["rng"], rng), "Unexpected RNG state")
            if last_opt is not None:
                unchanged(last_opt, opt, opt["steps"] == last_opt["steps"], ("weights", "m", "v"))
            if tick in REPLAY:
                replay(arm, tick, last_opt, opt, rows, frames, codec, net)
            last_opt = row = opt
        steps = row["steps"]
        require(steps.min() >= 0 and steps.max() <= tick-31 and steps.sum() == (tick-31)*budget,
                f"Wrong cumulative clocks at {tick}")
        require(row["mask"].sum() == (budget if tick > 31 else 0), f"Wrong mask size at {tick}")
        if old is not None:
            interval(old, row, rows["overlap"][previous_tick-31:tick-31])
        old, previous_tick = row, tick
    require({p.stem for p in (folder/"weights").glob("*.npy")} == seen, "Wrong weight inventory")
    print(arm, "verified", END-31, "trace rows,", len(SAVES), "saves and", len(AUDIT),
          "optimizer states. Distinct positions selected", int(np.count_nonzero(old["steps"])),
          flush=True)


def run(out, previous, vision):
    frames = inputs(previous)
    codec = shared_vision.load("cuda", folder=vision)
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    net = latent_wm.Model(codec.cfg).predictor.eval().cuda()
    require(sum(p.numel() for p in net.parameters()) == WIDTH, "Wrong predictor width")
    for arm in ARMS:
        audit(out/arm, arm, frames, codec, net)
        check_base(codec, frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "previous", "vision"):
        parser.add_argument("--"+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(**vars(parser.parse_args()))
