"""Task 00419. Verify one training life, including its saved masks and private Adam clocks."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import salience_check as prior
from salience_check import WIDTH, K, SEED, INITIAL, require

MILLION = "b69037cdd0ae3c1e8c8b2d3b295041321944b552d2f24daad30a751c90045b51"
PILOT = "a6ab9c9a44aecd6f9cf56a2370c432163c74c2c74aae00f8a922530198da0701"
FRAMES = "c8067a13fb8cc573e5f56a849ac40d2344e3402d2bbc60b64f7216c07ffb8450"
RATES = {"Random": 3.e-5, "Dense": 9.21758757463284e-6}
END = 1_000_000
SAVES = tuple(sorted({*prior.SAVES, *range(120000, 960001, 60000),
                      *(t-offset for t in (240000, 480000, 720000, 960000) for offset in (2000, 4000)),
                      *range(978000, END+1, 2000)}))
REPLAY = (32, 4001, 44001, 58001, 60001, 996001)
AUDIT = tuple(sorted({END, *REPLAY, *(t-1 for t in REPLAY)}))


def manifest(folder, expected):
    raw = (folder/"SHA256RESULT").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, f"Unexpected archive in {folder}")
    return {path: digest for digest, path in
            (line.split("  ", 1) for line in raw.decode().splitlines())}


def verified(root, files, name):
    path = root/name
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == files.get(name),
                f"File differs from the source manifest: {name}")
    return path


def pilot_vector(root, files, arm, tick):
    state = json.loads(verified(root, files, f"{arm}/state_{tick}.json").read_text())
    name = f"{arm}/weights/{state['weights']}.npy"
    vector = np.load(verified(root, files, name), mmap_mode="r", allow_pickle=False)
    prior.array(vector, (WIDTH,), np.float32, name)
    require(hashlib.sha256(vector).hexdigest() == state["weights"], f"Wrong pilot row {name}")
    return state, vector


def sources(million, pilot):
    files = manifest(million, MILLION)
    record = json.loads(verified(million, files, "stream/inputs.json").read_text())
    path = verified(million, files, "stream/frames.npy")
    frames = np.load(path, mmap_mode="r", allow_pickle=False)
    require(frames.shape == (END, 64, 64) and frames.dtype == np.uint8
            and record["visits"] == 500 and record["visit_ticks"] == 2000
            and record["order"] == ["Discs", "A", "Breakout"]
            and hashlib.sha256(frames).hexdigest() == record["sha256"] == FRAMES
            and hashlib.sha256(frames[:60000]).hexdigest() == prior.PREFIX,
            "Wrong vm-00402 tape or vm-00403 prefix")
    archive = manifest(pilot, PILOT)
    movement = json.loads(verified(pilot, archive, "movement.json").read_text())
    measured = {}
    for arm in RATES:
        start, stop = (pilot_vector(pilot, archive, arm, tick)[1].astype(np.float64)
                       for tick in (4000, 6000))
        measured[arm] = 100*np.sqrt(np.square(stop-start).sum()/np.square(start).sum())
        require(abs(measured[arm]-movement[arm]["first_visit"]) < 1.e-11,
                "Changed pilot displacement")
    ratio = measured["Random"]/measured["Dense"]
    require(abs(ratio*RATES["Random"]-RATES["Dense"]) < 1.e-17, "Wrong Dense rate")
    require(json.loads(verified(pilot, archive, "Random/state_0.json").read_text())["weights"]
            == INITIAL[0], "Wrong P1")
    return frames, archive


def exact(current, reference, name):
    require(current.shape == reference.shape and current.dtype == reference.dtype
            and current.tobytes() == reference.tobytes(), f"Changed {name}")


def compare_prefix(pilot, files, rows):
    with np.load(verified(pilot, files, "Random/trace.npz"), allow_pickle=False) as old:
        require(set(old) == set(rows), "Different vm-00403 trace fields")
        for key in old:
            exact(rows[key][:prior.END-31], old[key], f"vm-00403 trace/{key}")


def compare_optimizer(pilot, files, tick, state):
    name = f"Random/optimizer/{tick}.npz"
    with np.load(verified(pilot, files, name), allow_pickle=False) as old:
        require(set(old) == set(state), "Different optimizer fields")
        for key in state:
            value = np.packbits(state[key]) if key == "mask" else state[key]
            exact(value, old[key], f"vm-00403 {name}/{key}")


def checkpoint(folder, tick, pilot, files):
    meta = json.loads((folder/f"state_{tick}.json").read_text())
    require(meta["tick"] == tick and meta["steps"] == max(tick-31, 0), "Wrong saved tick")
    key = meta["weights"]
    w = np.load(folder/"weights"/f"{key}.npy", mmap_mode="r", allow_pickle=False)
    prior.array(w, (WIDTH,), np.float32, "weights")
    require(hashlib.sha256(w).hexdigest() == key, "Changed predictor")
    with np.load(folder/"clocks"/f"{tick}.npz", allow_pickle=False) as clocks:
        require(set(clocks) == {"steps"}, "Wrong clock archive")
        steps = prior.array(clocks["steps"], (WIDTH,), np.int32, "clocks")
    if tick:
        packed = np.load(folder/"masks"/f"{tick}.npy", allow_pickle=False)
        require(hashlib.sha256(packed).hexdigest() == meta["mask"], "Damaged mask")
        mask = prior.unpack(packed)
    else:
        require(meta["mask"] is None and key == INITIAL[0], "Incorrect initialization")
        mask = np.zeros(WIDTH, bool)
    if folder.name == "Random" and tick <= prior.END:
        old, vector = pilot_vector(pilot, files, "Random", tick)
        require(meta == old, f"Different vm-00403 state at {tick}")
        exact(w, vector, f"vm-00403 weights at {tick}")
        if tick:
            path = verified(pilot, files, f"Random/masks/{tick}.npy")
            exact(packed, np.load(path, allow_pickle=False), f"vm-00403 mask at {tick}")
        old_clock = verified(pilot, files, f"Random/clocks/{tick}.npy")
        previous = np.load(old_clock, allow_pickle=False)
        prior.array(previous, (WIDTH,), np.uint16, "pilot clocks")
        exact(steps, previous.astype(np.int32), f"vm-00403 clocks at {tick}")
    return dict(weights=w, mask=mask, steps=steps)


def selections(arm, device):
    """Recover each saved draw from the seed, independently of saved RNG states.

    Measure the CUDA generator increment for one full-width draw on the training
    device. CPU fixtures advance directly through the gaps between saved ticks.
    """
    gen = torch.Generator(device=device).manual_seed(SEED)
    if arm == "Random" and device.type == "cuda":
        base = gen.get_offset()
        torch.rand(WIDTH, generator=gen, device=device, dtype=torch.float32)
        stride = gen.get_offset()-base
        gen.set_offset(base)  # Tick 31 precedes the first draw. Discard the stride probe.
        require(stride > 0, "Random generator failed to advance")
        print("Measured CUDA increment per draw", stride, flush=True)
    position = 31
    for tick in sorted(set(SAVES[1:]) | set(AUDIT)):
        values = None
        if arm == "Random" and tick > 31:
            if device.type == "cuda":
                gen.set_offset(base+(tick-32)*stride)
            else:
                for _ in range(position+1, tick):
                    torch.rand(WIDTH, generator=gen, device=device, dtype=torch.float32)
            values = torch.rand(WIDTH, generator=gen, device=device, dtype=torch.float32).cpu().numpy()
        yield tick, gen.get_state().numpy(), values
        position = tick


def history(tick, row, budget, values, trace):
    steps, keep = row["steps"], row["mask"]
    require(steps.dtype == np.int32 and steps.min() >= 0 and steps.max() <= tick-31
            and steps.sum(dtype=np.int64) == (tick-31)*budget, f"Wrong clocks at {tick}")
    require(keep.sum() == (budget if tick > 31 else 0), f"Mask budget at {tick}")
    if values is not None:
        low, high = values[keep].min(), values[~keep].max()
        require(low >= high and low == trace["chosen_min"][tick-32]
                and high == trace["skipped_max"][tick-32], f"Different random draw at {tick}")


def adam(before, after, gradient, rate):
    """Use float64 and direct powers for the step-dependent Adam corrections."""
    keep = after["mask"]
    require(np.array_equal(after["steps"]-before["steps"], keep), "Incorrect individual clocks")
    prior.unchanged(before, after, ~keep, ("weights", "m", "v"))
    n = before["steps"][keep]+1
    w, m, v = (before[k][keep].astype(np.float64) for k in ("weights", "m", "v"))
    g = gradient[keep].astype(np.float64)
    m1, v1 = .9*m+.1*g, .999*v+.001*g*g
    gain = rate/(1.-np.power(.9, n))/(np.sqrt(v1/(1.-np.power(.999, n)))+1.e-8)
    expected = w-gain*m1
    # As in vm-00403, bound first-moment rounding before any sign cancellation.
    scale = .9*np.abs(m)+.1*np.abs(g)
    unit = np.finfo(np.float32)
    errors = {}
    for name, value, bound in (("m", m1, 5*scale), ("v", v1, 5*v1),
                               ("weights", expected, np.abs(expected)+16*gain*scale)):
        diff = np.abs(after[name][keep]-value)
        require((diff <= unit.eps*bound+unit.tiny).all(), f"Changed Adam {name}")
        errors[name] = float(diff.max())
    return errors


def replay(arm, tick, before, after, trace, frames, codec, net):
    device = next(net.parameters()).device
    clip = torch.from_numpy(frames[tick-32:tick].copy()).unsqueeze(0).to(device)
    vector = torch.from_numpy(before["weights"]).to(device)
    losses, g = prior.gradient(codec, net, vector, clip)
    j = tick-32
    exact(losses, trace["losses"][j], f"loss at {tick}")
    prior.selection(arm, before, after, g, device, trace["chosen_min"][j], trace["skipped_max"][j])
    errors = adam(before, after, g, RATES[arm])
    print(arm, tick, "matched losses, selection, clocks and idle positions. Max absolute errors",
          errors, flush=True)


def audit(folder, pilot, files, frames, codec, net):
    arm = folder.name
    device = next(net.parameters()).device
    budget = WIDTH if arm == "Dense" else K
    info = json.loads((folder/"info.json").read_text())
    for key, value in dict(arm=arm, seed=SEED, initial=INITIAL[0], model=codec.cfg, lr=RATES[arm],
                           steps=list(SAVES), k=budget, width=WIDTH, pilot=PILOT, million=MILLION,
                           frames_sha256=FRAMES, base_sha256=prior.shared_vision.SHA256).items():
        require(info[key] == value, f"Unexpected training metadata: {key}")
    if device.type == "cuda":
        card = "3090" if arm == "Random" else "4090"
        require(info["device"] == torch.cuda.get_device_name(device) and card in info["device"],
                f"Expected {arm} training and verification on the {card}")
    for path, pattern, expected in (
            (folder, "state_*.json", {f"state_{t}.json" for t in SAVES}),
            (folder/"masks", "*.npy", {f"{t}.npy" for t in SAVES if t}),
            (folder/"clocks", "*", {f"{t}.npz" for t in SAVES}),
            (folder/"optimizer", "*.npz", {f"{t}.npz" for t in AUDIT})):
        require({p.name for p in path.glob(pattern)} == expected, f"Wrong schedule in {path}")
    with patch.object(prior, "END", END):
        trace = prior.trace(folder, arm, budget)
    if arm == "Random":
        compare_prefix(pilot, files, trace)
    seen = set()
    old = last_opt = None
    old_tick = 31
    for tick, rng, values in selections(arm, device):
        saved = 0 if tick == 31 else tick
        row = None
        if saved in SAVES:
            row = checkpoint(folder, saved, pilot, files)
            seen.add(hashlib.sha256(row["weights"]).hexdigest())
        if tick in AUDIT:
            opt = prior.optimizer(folder, tick)
            exact(opt["rng"], rng, f"RNG state at {tick}")
            if row is not None:
                for key in row:
                    exact(row[key], opt[key], f"checkpoint {tick}/{key}")
            if arm == "Random" and tick in prior.AUDIT:
                compare_optimizer(pilot, files, tick, opt)
            if last_opt is not None:
                idle = opt["steps"] == last_opt["steps"]
                prior.unchanged(last_opt, opt, idle, ("weights", "m", "v"))
            if tick in REPLAY:
                replay(arm, tick, last_opt, opt, trace, frames, codec, net)
            last_opt = row = opt
        history(tick, row, budget, values, trace)
        if old is not None:
            prior.interval(old, row, trace["overlap"][old_tick-31:tick-31])
        old, old_tick = row, tick
    require({p.stem for p in (folder/"weights").glob("*.npy")} == seen, "Wrong weight inventory")
    if arm == "Random":
        print("Matched all vm-00403 Random trace arrays,", len(prior.SAVES),
              "checkpoints and masks, clocks and", len(prior.AUDIT), "private optimizer dumps.")
        print("Verified every saved random draw from the seed.")
    print(arm, "verified", END-31, "trace rows,", len(SAVES), "saves,", len(AUDIT),
          "optimizer states. Final int32 clocks min/max/total", old["steps"].min(),
          old["steps"].max(), old["steps"].sum(dtype=np.int64), flush=True)


def run(out, vision, pilot, million, arm):
    frames, files = sources(million, pilot)
    codec = prior.shared_vision.load("cuda", folder=vision)
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    net = prior.latent_wm.Model(codec.cfg).predictor.eval().cuda()
    require(sum(p.numel() for p in net.parameters()) == WIDTH, "Wrong predictor width")
    audit(out/arm, pilot, files, frames, codec, net)
    prior.check_base(codec, frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "pilot", "million"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--arm", choices=tuple(RATES), required=True)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(**vars(args))
