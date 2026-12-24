"""Task 00429. Audit the depth insertion and both grown Adam boundary updates."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

import command_verify as Q
from command_verify import R, V, digest, prior, read_json, require
from movecheck_features import PARENT
import square_verify as S

OLD, NEW, TAIL = 2699200, 5398400, 384
TICKS = (0, 1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 64, 128, 256, 500, 10000, 100000, 200000)
EXTRA = (12, 20, 24, 28, 64, 128, 256)
SEED = 42901


def added(net):
    """Build the additional blocks independently using the original block's forward path."""
    template = deepcopy(net.blocks[0]).cpu()
    require(len(net.blocks) == 6 and template.heads == 4 and
            sum(p.numel() for p in net.parameters()) == OLD and
            sum(p.numel() for p in net.norm.parameters()) == TAIL,
            "Wrong original predictor")
    blocks = nn.ModuleList()
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.set_rng_state(torch.Generator().manual_seed(SEED).get_state())
        for width in (800, 800, 776, 776, 776, 776):
            b = deepcopy(template)
            b.n1.reset_parameters()
            b.n2.reset_parameters()
            # Consume even the discarded exit draws, in qkv, projection, up, down order.
            sizes = ((192, 576), (192, 192), (192, width), (width, 192))
            b.qkv, b.proj, b.mlp[0], b.mlp[2] = [
                nn.Linear(i, j, bias=(width == 800)) for i, j in sizes]
            for layer in (b.proj, b.mlp[2]):
                for p in layer.parameters():
                    p.zero_()
            blocks.append(b)
    require(sum(p.numel() for p in blocks.parameters()) == NEW-OLD, "Wrong added size")
    return blocks


def combine(old, fresh):
    """The final norm is serialized after every block, including the new ones."""
    return np.concatenate((old[:-TAIL], fresh, old[-TAIL:]))


def clocks(t):
    return combine(np.full(OLD, 100000+t, np.int32), np.full(NEW-OLD, t, np.int32))


def initial(parent, source, blocks):
    source("Ordinary/optimizer/100000.npz")
    old = V.optimizer(parent/"Ordinary", 100000)
    ref = np.load(source("Ordinary/weights/100000.npy"), allow_pickle=False)
    R.exact(old["weights"], ref, "taught state")
    fresh = nn.utils.parameters_to_vector(blocks.parameters()).detach().cpu().numpy()
    zeros = np.zeros_like(fresh)
    return dict(weights=combine(old["weights"], fresh), m=combine(old["m"], zeros),
                v=combine(old["v"], zeros), steps=clocks(0), mask=clocks(0) > 0)


def identity(before, after, original, blocks):
    """Old parameters and moments match vm411. Only exits of the new blocks may change."""
    for key in ("weights", "m", "v"):
        x = after[key]
        R.exact(np.concatenate((x[:OLD-TAIL], x[-TAIL:])), original[key], "old "+key)
    start = OLD-TAIL
    for name, param in blocks.named_parameters():
        span = slice(start, start+param.numel())
        start = span.stop
        if ".proj." in name or ".mlp.2." in name:
            require(all(after[key][span].any() for key in ("weights", "m", "v")),
                    "Unchanged residual exit "+name)
        else:
            for key in ("weights", "m", "v"):
                R.exact(after[key][span], before[key][span], "internal "+name+" "+key)
    require(start == NEW-TAIL, "Unexpected serialized size")


def windows(source, million, info):
    """Recover the original cursor tail and both motion sequences from authenticated sources."""
    with np.load(source("demos.npz"), allow_pickle=False) as demos:
        commands = V.build(demos["teach"])
    require(commands.shape == (100000, 8) and digest(commands) == info["first"],
            "Wrong teacher history")
    table, signals = S.boards(), S.lights(112000)
    require(digest(table) == info["book"] and digest(signals) == info["lights"],
            "Wrong square signal or board")
    tail = S.render(99999, commands, table, signals)
    tape = V.motion(million, tail)
    require(tape.shape == (200031, 64, 64) and digest(tape) == info["motion"],
            "Different motion stream")
    return {t: Q.window(100000+t, "Ordinary", None, None, None, tape) for t in (1, 100001)}


def trace(folder, count, width):
    data = np.load(folder/"trace.npy", allow_pickle=False)
    prior.array(data, (count, 6), np.float32, "trace")
    require((data[:, :2] >= 0).all() and (data[:, 2] == width).all() and
            data[0, 3] == OLD and (data[1:, 3] == width).all() and not data[:, 4:].any(),
            "Incorrect dense training trace")
    return data


def weight(folder, t, width=NEW):
    x = np.load(folder/"weights"/f"{t}.npy", allow_pickle=False)
    prior.array(x, (width,), np.float32, "weights")
    require(read_json(folder/f"state_{t}.json") == dict(tick=t, sha256=digest(x)),
            f"Different {folder.name} state {t}")
    return x


def snapshot(folder, t):
    audit = t == 100001
    with np.load(folder/("audit" if audit else "adam")/f"{t}.npz", allow_pickle=False) as f:
        row = dict(f)
    if not audit:
        require("weights" not in row, "Unexpected Adam snapshot")
        row["weights"] = weight(folder, t)
    require(set(row) == {"weights", "m", "v"}, "Unexpected snapshot keys")
    for key, x in row.items():
        prior.array(x, (NEW,), np.float32, key)
    require((row["v"] >= 0).all(), "Negative second moment")
    # The archive stores moments. Dense step counts follow from the trace and insertion time.
    return dict(row, steps=clocks(t), mask=np.ones(NEW, bool))


def records(out, source, info):
    for arm, width, saved in (("Base", OLD, EXTRA), ("Grown", NEW, TICKS)):
        folder = out/arm
        ticks = TICKS[:15] if arm == "Base" else TICKS
        expected = dict(motion=info["motion"], parent=PARENT, vision=V.shared_vision.SHA256,
                        device=torch.cuda.get_device_name(0), lr=3e-5, width=width,
                        seed=SEED, ticks=list(ticks))
        metadata = read_json(folder/"info.json")
        require(all(metadata[k] == v for k, v in expected.items()) and "4090" in metadata["device"],
                f"Changed training settings for {arm}")
        require({p.stem for p in (folder/"weights").glob("*.npy")} == set(map(str, saved)),
                f"Changed {arm} checkpoints")
        for t in saved:
            weight(folder, t, width)
    ref = np.load(source("Ordinary/trace.npy"), mmap_mode="r", allow_pickle=False)
    base = trace(out/"Base", 500, OLD)
    R.exact(base, ref[100000:100500], "baseline continuation")
    rows = trace(out/"Grown", 200000, NEW)
    R.exact(rows[0, :2], base[0, :2], "first losses")
    return rows


def run(out, parent, million, vision):
    torch.use_deterministic_algorithms(True)
    files = R.manifest(parent, PARENT)

    def source(name):
        return R.verified(parent, files, name)

    info = read_json(source("Ordinary/info.json"))
    rows = records(out, source, info)
    clips = windows(source, million, info)
    codec, net = V.initial(vision, "cuda")
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    folder = out/"Grown"
    blocks = added(net)
    start = initial(parent, source, blocks)
    R.exact(weight(folder, 0), start["weights"], "grown initialization")
    net.blocks.extend(blocks.cuda())
    net.requires_grad_(True)
    for t in (1, 100001):
        before = start if t == 1 else snapshot(folder, t-1)
        after = snapshot(folder, t)
        if t == 1:
            source("Ordinary/optimizer/100001.npz")
            identity(before, after, V.optimizer(parent/"Ordinary", 100001), blocks)
        errors = Q.replay(before, after, "Grown", clips[t], rows[t-1], codec, net)
        print(t, "matched both losses and per-coordinate Adam. Max errors", errors, flush=True)
    snapshot(folder, 200000)
    V.check_base(codec, frozen)
    print("Verified original motion, 500 baseline rows, 200000 dense updates in the trace,",
          "seeded depth insertion, original first step, both switches and frozen vision", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "parent", "million", "vision"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(**vars(parser.parse_args()))
