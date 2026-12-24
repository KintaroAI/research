"""Task 00421. Verify one training life against the original vm-00402 stream."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import ratecontrol_check as R
from ratecontrol_check import prior, require
from writebudget_check import nested

END = 400_000
FRAMES = "e5de4b9f065607be560f55b56e73731c95245110465bb42b7661720eb48c5b6c"
ARMS = ("Ordinary", "Slow", "Random", "Thirty")
RATES = dict(Ordinary=3.e-5, Slow=9.21758757463284e-6, Random=3.e-5, Thirty=3.e-5)
BUDGET = dict(Ordinary=2_699_200, Slow=2_699_200, Random=269_920, Thirty=809_760)
SWITCHES = (100_000, 200_000, 300_000)
SAVES = tuple(sorted({0, *(t+d for t in (0, *SWITCHES)
                          for d in (500, 2000, 10000, 25000, 50000, 75000, 100000)),
                      *(t+d for t in SWITCHES for d in (32, 100, 1000, 4000))}))
REPLAY = (32, 100_001, 200_001, 300_001, END)
AUDIT = tuple(t for end in REPLAY for t in (end-1, end))


def windows(frames):
    """Hash complete visits in order and keep only the five 32-frame audit windows."""
    # Original visit numbers, zero-based. Each run of A uses a distinct set of 50 clips.
    visits = (*range(1, 150, 3), *range(0, 150, 3), *range(2, 150, 3), *range(151, 300, 3))
    digest = hashlib.sha256()
    for i in visits:
        digest.update(frames[2000*i:2000*(i+1)])
    require(len(set(visits)) == END//2000 and digest.hexdigest() == FRAMES,
            "Wrong reordered frame sequence")
    clips = {}
    for t in REPLAY:
        # The update immediately after a switch uses 31 old frames and one new one.
        idx = [2000*visits[j//2000]+j%2000 for j in range(t-32, t)]
        clips[t] = frames[idx]
    return clips


def inputs(million):
    files = R.manifest(million, R.MILLION)
    record = json.loads(R.verified(million, files, "stream/inputs.json").read_text())
    path = R.verified(million, files, "stream/frames.npy")
    frames = np.load(path, mmap_mode="r", allow_pickle=False)
    require(record["ticks"] == 1_000_000 and record["visits"] == 500
            and record["visit_ticks"] == 2000 and record["order"] == ["Discs", "A", "Breakout"]
            and frames.shape == (1_000_000, 64, 64) and frames.dtype == np.uint8
            and hashlib.sha256(frames).hexdigest() == record["sha256"] == R.FRAMES,
            "Unexpected vm-00402 stream")
    return windows(frames)


def rule(arm):
    return "Random" if arm in ("Random", "Thirty") else "Dense"


def metadata(folder, codec, device):
    arm = folder.name
    info = json.loads((folder/"info.json").read_text())
    expected = dict(arm=arm, seed=41801, initial=R.INITIAL[0], model=codec.cfg, lr=RATES[arm],
                    steps=list(SAVES), k=BUDGET[arm], width=R.WIDTH, million=R.MILLION,
                    frames_sha256=FRAMES, base_sha256=prior.shared_vision.SHA256)
    for key, value in expected.items():
        require(info[key] == value, f"Incorrect {arm} training metadata: {key}")
    if device.type == "cuda":
        card = "3090" if rule(arm) == "Random" else "4090"
        require(info["device"] == torch.cuda.get_device_name(device) and card in info["device"]
                and info["torch"] == str(torch.__version__) and info["cuda"] == torch.version.cuda,
                f"Expected original {arm} training environment on {card}")
    for path, pattern, expected in (
            (folder, "state_*.json", {f"state_{t}.json" for t in SAVES}),
            (folder/"clocks", "*.npz", {f"{t}.npz" for t in SAVES}),
            (folder/"masks", "*.npy", {f"{t}.npy" for t in SAVES if t}),
            (folder/"optimizer", "*.npz", {f"{t}.npz" for t in AUDIT})):
        require({p.name for p in path.glob(pattern)} == expected, f"Wrong schedule in {path}")


def read_trace(folder):
    with patch.object(prior, "END", END):
        return prior.trace(folder, rule(folder.name), BUDGET[folder.name])


def compare_traces(small, large):
    R.exact(small["losses"][0], large["losses"][0], "initial random loss")
    require((small["skipped_max"] >= large["chosen_min"]).all(), "Inverted draw cutoffs")
    ties = small["chosen_min"] == large["skipped_max"]
    strict = ~(ties[1:] | ties[:-1])
    require((small["overlap"][1:][strict] <= large["overlap"][1:][strict]).all(),
            "Inconsistent paired overlaps")
    return ties


def snapshot(folder, tick, rng, seen):
    saved = 0 if tick == 31 else tick
    row = None
    if saved in SAVES:
        # Same archive format as vm-00404. Its short pilot prefix does not apply to this stream.
        with patch.object(prior, "END", -1):
            row = R.checkpoint(folder, saved, None, None)
        seen.add(hashlib.sha256(row["weights"]).hexdigest())
    if tick in AUDIT:
        opt = prior.optimizer(folder, tick)
        R.exact(opt["rng"], rng, f"{folder.name} RNG at {tick}")
        if row is not None:
            for key in row:
                R.exact(row[key], opt[key], f"{folder.name} checkpoint {tick}/{key}")
        row = opt
    return row


def replay(arm, tick, before, after, trace, clip, codec, net):
    device = next(net.parameters()).device
    weights = torch.from_numpy(before["weights"]).to(device)
    frames = torch.from_numpy(clip).unsqueeze(0).to(device)
    losses, g = prior.gradient(codec, net, weights, frames)
    j = tick-32
    R.exact(losses, trace["losses"][j], f"{arm} loss at {tick}")
    prior.selection(rule(arm), before, after, g, device, trace["chosen_min"][j],
                    trace["skipped_max"][j])
    errors = R.adam(before, after, g, RATES[arm])
    print(arm, tick, "matched losses, selection, clocks and idle positions. Max absolute errors",
          errors, flush=True)


def selections(arm, device):
    with patch.multiple(R, SAVES=SAVES, AUDIT=AUDIT):
        yield from R.selections(rule(arm), device)


def audit(folder, clips, codec, net):
    arm, device = folder.name, next(net.parameters()).device
    paired = arm == "Thirty"
    paths = {arm: folder}
    if paired:
        paths["Random"] = folder.parent/"Random"
    for path in paths.values():
        metadata(path, codec, device)
    traces = {name: read_trace(path) for name, path in paths.items()}
    if paired:
        ties = compare_traces(traces["Random"], traces[arm])
    seen = {name: set() for name in paths}
    old, old_tick, last_opt = {}, 31, None
    totals = np.zeros(3, np.int64)
    draws = 0
    for tick, rng, values in selections(arm, device):
        span = slice(old_tick-31, tick-31)
        rows = {}
        for name, path in paths.items():
            row = rows[name] = snapshot(path, tick, rng, seen[name])
            R.history(tick, row, BUDGET[name], values, traces[name])
            if tick > 31:
                prior.interval(old[name], row, traces[name]["overlap"][span])
        row = rows[arm]
        if tick in AUDIT:
            if last_opt is not None:
                idle = row["steps"] == last_opt["steps"]
                prior.unchanged(last_opt, row, idle, ("weights", "m", "v"))
            if tick in REPLAY:
                replay(arm, tick, last_opt, row, traces[arm], clips[tick], codec, net)
            last_opt = row
        if values is not None:
            draws += 1
        if paired and tick > 31:
            small = rows["Random"]
            diff = nested(small["mask"], row["mask"], values, device)
            totals += diff
            if any(diff):
                print(tick, "tied positions omitted from 30%, reranked 10%, reranked 30%", diff)
            extra = (row["steps"]-old[arm]["steps"])-(small["steps"]-old["Random"]["steps"])
            require(extra.min() >= -int(ties[span].sum()), f"Non-nested clock increments at {tick}")
            if tick == 32:
                common = small["mask"] & row["mask"]
                for field in ("weights", "m", "v"):
                    R.exact(small[field][common], row[field][common], f"common first {field}")
        old, old_tick = rows, tick
    for name, path in paths.items():
        require({p.stem for p in (path/"weights").glob("*.npy")} == seen[name],
                f"Wrong {name} weight inventory")
    if paired:
        print("Shared draws", draws, "common cutoff ties across trace", int(ties.sum()),
              "missing 10% positions at saves", int(totals[0]),
              "tied replacements on reranking 10% and 30%", totals[1:].tolist())
    steps = old[arm]["steps"]
    print(arm, "verified", END-31, "trace rows,", len(SAVES), "saves,", len(AUDIT),
          "optimizer states,", draws, "saved random draws. Final int32 clocks min/max/total",
          steps.min(), steps.max(), steps.sum(dtype=np.int64), flush=True)
    return draws, totals.tolist()


def run(out, vision, million, arm):
    clips = inputs(million)
    codec = prior.shared_vision.load("cuda", folder=vision)
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    net = prior.latent_wm.Model(codec.cfg).predictor.eval().cuda()
    require(sum(p.numel() for p in net.parameters()) == R.WIDTH, "Wrong predictor width")
    audit(out/arm, clips, codec, net)
    prior.check_base(codec, frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "million"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(**vars(args))
