"""Tasks 00423–00425. Check cursor training inputs, continuation state and sampled updates."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import cursor_check as C
import cursor_verify as V
from cursor_verify import digest, require
from longabsence_check import compare_traces
import ratecontrol_check as R
from ratecontrol_check import prior
import writebudget_check as W

PARENT = "07dccd975c7a1d2328ec39fdc1c1c45fb15942c19df6cad8679e664936b002e9"
ARMS = {408: ("Mixed", "Fresh"), 409: ("Return",), 410: ("Slow", "Random", "Thirty")}
START = {408: 100000, 409: 300500, 410: 0}
SAVES = {
    408: tuple(100000+d for d in (0, 1, 2, 4, 8, 16, 32, 500)),
    409: tuple(300000+d for d in (0, 32, 100, 500, 2000, 6000, 12000)),
    410: tuple(sorted((*C.SAVES, 100001, 100002, 100004, 100008, 100016, 302000, 306000, 312000))),
}
REPLAY = {408: (100001, 100006, 100032, 100500), 409: (300501, 300506, 312000),
          410: (1, 6, 100001, 200001, 300001, 312000)}
AUDIT = {n: tuple(sorted({t-i for t in ticks for i in (0, 1)})) for n, ticks in REPLAY.items()}
SPARSE = {"Random": 269920, "Thirty": 809760}


def rate(arm):
    return 9.21758757463284e-6 if arm == "Slow" else 3.e-5


def read_json(path):
    return json.loads(path.read_text())


def check_demos(out, source, number, info):
    starts, legal = C.trials()
    C.check_layouts(starts)
    size = 500 if number == 408 else 12000
    with np.load(out/"demos.npz", allow_pickle=False) as f, np.load(source, allow_pickle=False) as p:
        first, last = f["teach"], f["return"]
        R.exact(first, p["teach"], "vm-00407 practice")
        R.exact(last[:500], p["return"], "vm-00407 return prefix")
    for rows, length, seed in ((first, 100000, 42202), (last, size, 42203)):
        C.array(rows, (length, 4), np.uint8, "demonstrations")
        C.demonstration(rows, seed, starts, legal)
    # Build the entire sequence so the first continued update gets its real previous history.
    first, last = V.build(first), V.build(last)
    require(info["first"] == digest(first) and info["last"] == digest(last),
            "Different demonstration windows")
    return first, last


def window(tick, arm, images, first, last, tape):
    if tick <= 100000:
        return np.repeat(images[first[tick-1]], 4, axis=0)
    if tick > 300000:
        return np.repeat(images[last[tick-300001]], 4, axis=0)
    # tape[0:31] contains the final cursor frames, tape[31] the first Discs observation.
    end = 31 + tick-100000 + (31 if arm == "Fresh" else 0)
    return tape[end-32:end].copy()


def inputs(out, parent, files, million, number, arm, info):
    original = read_json(R.verified(parent, files, "info.json"))
    first, last = check_demos(out, R.verified(parent, files, "demos.npz"), number, info)
    images = np.tile(C.render().reshape(1296, 64, 64), (6, 1, 1))
    for i, command in enumerate(b"UDLRC", 1):
        images[i*1296:(i+1)*1296, :16, :16] = C.SIGNALS[command]
    require(digest(images) == original["book"] == info["book"] and
            digest(first) == original["first"] and digest(last[:500]) == original["last"],
            "Different rendering or parent practice")
    tail = np.repeat(images[first[-1]], 4, axis=0)
    tape = V.motion(million, tail)
    require(digest(tape) == info["motion"] == original["motion"]
            and tape.shape == (200031, 64, 64), "Different motion sequence")
    return {t: window(t, arm, images, first, last, tape) for t in REPLAY[number]}


def metadata(folder, number, codec, device):
    arm = folder.name
    require(arm in ARMS[number], "Unexpected training arm")
    info = read_json(folder/"info.json")
    expected = dict(number=number, arm=arm, initial=R.INITIAL[0], resumed=START[number],
                    model=codec.cfg, width=R.WIDTH, k=SPARSE.get(arm, R.WIDTH), lr=rate(arm),
                    seed=41801, frames=R.FRAMES, vision=V.shared_vision.SHA256,
                    saves=list(SAVES[number]), optimizer=list(AUDIT[number]))
    for key, value in expected.items():
        require(info[key] == value, f"Wrong training metadata: {key}")
    if device.type == "cuda":
        card = "3090" if arm == "Slow" else "4090"
        require(info["device"] == torch.cuda.get_device_name(device) and card in info["device"]
                and info["torch"] == str(torch.__version__) and info["cuda"] == torch.version.cuda,
                "Different training environment")
    for path, pattern, names in (
            (folder/"weights", "*.npy", {f"{t}.npy" for t in SAVES[number]}),
            (folder, "state_*.json", {f"state_{t}.json" for t in SAVES[number]}),
            (folder/"optimizer", "*.npz", {f"{t}.npz" for t in AUDIT[number]})):
        require({p.name for p in path.glob(pattern)} == names, f"Unexpected files in {path}")
    return info


def trace(folder, start, end):
    data = np.load(folder/"trace.npy", allow_pickle=False)
    prior.array(data, (end-start, 6), np.float32, "trace")
    arm = folder.name
    k = SPARSE.get(arm, R.WIDTH)
    overlap = data[:, 3]
    require((data[:, :2] >= 0).all() and (data[:, 2] == k).all()
            and (overlap == overlap.astype(np.int32)).all()
            and 0 <= overlap.min() <= overlap.max() <= k, "Bad losses or write counts")
    if arm in SPARSE:
        require(not start and not overlap[0] and data[:, 5].min() >= 0
                and data[:, 4].max() < 1 and (data[:, 4] >= data[:, 5]).all(),
                "Invalid random ranking")
    else:
        require(overlap[0] == (k if start else 0) and (overlap[1:] == k).all()
                and not data[:, 4:].any(), "Invalid dense trace")
    return data


def optimizer(folder, tick):
    if folder.name in SPARSE:
        return prior.optimizer(folder, tick)
    return V.optimizer(folder, tick)


def compare_parent(folder, number, parent, files, rows):
    start = START[number]
    R.verified(parent, files, f"optimizer/{start}.npz")
    old, current = V.optimizer(parent, start), optimizer(folder, start)
    for key in ("weights", "m", "v", "steps"):
        R.exact(current[key], old[key], f"parent {key} at {start}")
    if not start:
        require(not old["m"].any() and not old["v"].any()
                and digest(old["weights"]) == R.INITIAL[0], "Wrong fresh optimizer")
    if folder.name == "Mixed":
        # All 500 continuations use the exact windows from the original 4090 life.
        original = np.load(R.verified(parent, files, "trace.npy"), mmap_mode="r", allow_pickle=False)
        R.exact(rows, original[start:start+len(rows)], "vm-00407 Mixed continuation")
        R.verified(parent, files, "optimizer/100001.npz")
        next_old = V.optimizer(parent, 100001)
        for key, value in optimizer(folder, 100001).items():
            R.exact(value, next_old[key], f"vm-00407 first switch {key}")
    for t in SAVES[number]:
        weights = np.load(folder/"weights"/f"{t}.npy", mmap_mode="r", allow_pickle=False)
        prior.array(weights, (R.WIDTH,), np.float32, "predictor")
        meta = read_json(folder/f"state_{t}.json")
        require(meta == dict(tick=t, steps=t, sha256=digest(weights)), f"Invalid predictor at {t}")
        if t in AUDIT[number]:
            R.exact(weights, optimizer(folder, t)["weights"], f"optimizer snapshot at {t}")
        if t <= start or (folder.name == "Mixed" and t in C.SAVES):
            path = R.verified(parent, files, f"weights/{t}.npy")
            R.exact(weights, np.load(path, mmap_mode="r", allow_pickle=False),
                    f"vm-00407 predictor at {t}")


def replay(before, after, arm, clip, row, codec, net):
    device = next(net.parameters()).device
    weights = torch.from_numpy(before["weights"]).to(device)
    losses, g = prior.gradient(codec, net, weights, torch.from_numpy(clip[None]).to(device))
    R.exact(losses, row[:2], "replayed losses")
    prior.selection("Random" if arm in SPARSE else "Dense", before, after, g, device, row[4], row[5])
    return R.adam(before, after, g, rate(arm))


def draws(ticks, device):
    # vm-00404 started at frame 32. Its RNG helper counts 31 pre-training frames.
    with patch.multiple(R, SAVES=(0,), AUDIT=tuple(t+31 for t in ticks)):
        for tick, rng, values in R.selections("Random", device):
            yield tick-31, rng, values


def masks(folder, rows, device):
    paired = folder.name == "Thirty"
    traces = {folder.name: rows}
    if paired:
        traces["Random"] = trace(folder.parent/"Random", 0, len(rows))
    series = {name: dict(losses=a[:, :2], overlap=a[:, 3].astype(np.int32),
                         chosen_min=a[:, 4], skipped_max=a[:, 5]) for name, a in traces.items()}
    if paired:
        ties = compare_traces(series["Random"], series["Thirty"])
    old, start = {}, 0
    totals = np.zeros(3, np.int64)
    for tick, rng, values in draws(AUDIT[410], device):
        current = {}
        for name, data in series.items():
            row = current[name] = optimizer(folder.parent/name, tick)
            R.exact(row["rng"], rng, f"{name} RNG state at {tick}")
            R.history(tick+31, row, SPARSE[name], values, data)
            if tick:
                prior.interval(old[name], row, data["overlap"][start:tick])
                idle = old[name]["steps"] == row["steps"]
                prior.unchanged(old[name], row, idle, ("weights", "m", "v"))
        if paired and tick:
            small, large = current["Random"], current["Thirty"]
            totals += W.nested(small["mask"], large["mask"], values, device)
            difference = ((large["steps"]-old["Thirty"]["steps"])
                          - (small["steps"]-old["Random"]["steps"]))
            require(difference.min() >= -int(ties[start:tick].sum()),
                    f"Non-nested clock increments ending at {tick}")
            if tick == 1:
                common = small["mask"] & large["mask"]
                for key in ("weights", "m", "v"):
                    R.exact(small[key][common], large[key][common], f"shared first {key}")
        old, start = current, tick
    if paired:
        print("Shared boundary ties in trace", int(ties.sum()), "missing 10% positions at saves",
              int(totals[0]), "tied reranking differences 10% and 30%", totals[1:].tolist())
    steps = old[folder.name]["steps"]
    print(folder.name, "verified", len(AUDIT[410])-1, "saved draws and clocks. Min/max/total",
          steps.min(), steps.max(), steps.sum(dtype=np.int64), flush=True)
    return totals.tolist()


def run(out, vision, discs, million, parent, number, arm):
    files = R.manifest(parent, PARENT)
    folder = out/arm
    require(digest((discs/"Run/972000.pt").read_bytes()) ==
            "e0bac0fc197b34fd6ca1651a0172bc9f863097c7a85f64c5b385cb41c451ea48"
            and digest(V.checkpoint(discs/"Run", 972000, "Pixels")["weights"].numpy()) == R.INITIAL[0],
            "Wrong P1 archive")
    codec, net = V.initial(vision, "cuda")
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    net.requires_grad_(True)
    device = next(net.parameters()).device
    info = metadata(folder, number, codec, device)
    clips = inputs(out, parent, files, million, number, arm, info)
    rows = trace(folder, START[number], SAVES[number][-1])
    compare_parent(folder, number, parent, files, rows)
    if arm in SPARSE:
        masks(folder, rows, device)
    for t in REPLAY[number]:
        old, new = optimizer(folder, t-1), optimizer(folder, t)
        errors = replay(old, new, arm, clips[t], rows[t-1-START[number]], codec, net)
        print(arm, t, "matched both losses, selections and reference Adam. Max errors", errors,
              flush=True)
    V.check_base(codec, frozen)
    print(arm, "matched parent, frozen vision, demos, held-out exclusion, motion and",
          len(rows), "new updates,", len(SAVES[number]), "predictors,", len(AUDIT[number]),
          "optimizer states.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--number", type=int, choices=tuple(ARMS), required=True)
    parser.add_argument("--arm", required=True)
    for name in ("out", "vision", "discs", "million", "parent"):
        parser.add_argument("--"+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    run(**vars(parser.parse_args()))
