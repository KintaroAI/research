"""Task 00452. Independently reconstruct the visual probes and audit the measured readout."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import cursor_check as cursor
import cursorblock_check as block
from cursor_check import array, require
from ratecontrol_check import exact
import shared_vision
import square_check

TICKS = (500, 3000, 6000, 12000, 20000)
SIGMA = (0, 25, 50, 75)
ARMS = ("Clean", "Denoise")
END = TICKS[-1]
GROUPS = ("empty", "blocked", "overlap")
SHAPE = (1224, 4, 64, 64)


def layouts():
    starts, _ = cursor.trials()
    cursor.check_layouts(starts)
    empty = starts[:180].copy()
    empty[:, 2] = -1
    overlap = [(g, g, b) for g in range(36) for b in (g ^ 1, 6*((g//6) ^ 1)+g % 6)]
    base = np.concatenate([empty, block.trials(), np.array(overlap, np.int16)])
    groups = np.repeat(np.array(GROUPS, "S8"), (180, 360, 72))
    return np.tile(base, (2, 1)), np.tile(groups, 2)


def targets(starts):
    n = len(starts)//2
    images = square_check.render()
    c, g, b = starts[:n].T
    boards = images[c, g]
    boards[b >= 0] = block.render(images, starts[:n][b >= 0])
    frames = np.repeat(np.tile(boards, (2, 1, 1))[:, None], 4, axis=1)
    ids = np.random.default_rng(45204).permutation(np.arange(n) % 5)
    codes = np.r_[np.full(n, b"?"), square_check.CODES[ids]]
    rng = np.random.default_rng(45205)
    for i, command in enumerate(ids, n):
        x = 8+10*command
        for frame in frames[i]:
            patch = np.full(64, 48, np.uint8)
            patch[rng.permutation(64)[:48]] = 225
            frame[4:12, x:x+8] = patch.reshape(8, 8)
    return frames, codes


def samples(out):
    starts, groups = layouts()
    target, actions = targets(starts)
    with np.load(out/"samples.npz", allow_pickle=False) as f:
        fields = dict(starts=starts, group=groups, target=target, actions=actions)
        require(set(f.files) == {*fields, *(f"input_{k}" for k in SIGMA)}, "Unexpected probe fields")
        for key, value in fields.items():
            exact(f[key], value, "probe "+key)
        noise = np.random.default_rng(45206).standard_normal(SHAPE, dtype=np.float32)
        for k in SIGMA:
            expected = np.rint(noise*k+target).clip(0, 255).astype(np.uint8)
            exact(f[f"input_{k}"], expected, f"probe input at sigma {k}")
            fields[k] = expected
    print("Matched all probe boards, command positions, lights and scaled noise.", flush=True)
    return fields


def eligible(held):
    """Independently enumerate legal layouts including all overlap and empty cases."""
    forbidden = set(map(tuple, held.tolist()))
    return {(c, g, b) for c in range(36) for g in range(36) if (c, g) not in forbidden
            for b in range(-1, 36) if b not in (c, g, g ^ 1, 6*((g//6) ^ 1)+g % 6)}


def check_pool(pool, starts):
    expected = eligible(starts[:180, :2])
    array(pool, (len(expected), 3), np.int16, "training pool")
    require(set(map(tuple, pool.tolist())) == expected, "Wrong or duplicate training boards")
    require(expected.isdisjoint(map(tuple, starts.tolist())), "Probe layout leaks into training")


def cells(x):
    """Read out 36 tiles, dropping the one-pixel gutter at each cell's top and left."""
    n, frames = x.shape[:2]
    panel = x[:, :, 16:64, 8:56].reshape(n, frames, 6, 8, 6, 8)
    return panel.swapaxes(3, 4).reshape(n, frames, 36, 8, 8)[..., 1:, 1:]


def objects(starts, tiles):
    """Score each object by the reduction in squared error over a 37-gray unoccupied tile."""
    y, x = np.mgrid[-3:4, -3:4]
    cross = ((x == 0) & (abs(y) <= 2)) | ((y == 0) & (abs(x) <= 2))
    ring = (x*x+y*y >= 6) & (x*x+y*y <= 12)

    def gain(mask, d):
        n = int(mask.sum())
        total = tiles[..., mask].sum(-1, dtype=np.int32)
        return d*(2*total-(74+d)*n)

    cur, goal = gain(cross, 131), gain(ring, 209)
    block_gain = gain(np.ones_like(cross), 85)
    scores = np.stack([np.zeros_like(cur), cur, goal, cur+goal, block_gain], axis=-1)
    kind = scores.argmax(-1)
    tie = ((scores == scores.max(-1, keepdims=True)).sum(-1) > 1).any(-1)
    positions = np.arange(36)[None, None]
    result = {}
    for j, (name, votes) in enumerate((("cursor", (kind == 1) | (kind == 3)),
                                       ("goal", (kind == 2) | (kind == 3)),
                                       ("block", kind == 4))):
        expected = starts[:, j, None, None] == positions
        result[name] = ~tie & (votes == expected).all(-1)
    good = result["cursor"] & result["goal"] & result["block"]
    return dict(cursor_frames=int(result["cursor"].sum()), goal_frames=int(result["goal"].sum()),
                block_frames=int(result["block"].sum()), exact_frames=int(good.sum()),
                exact_clips=int(good.all(1).sum()), tied_frames=int(tie.sum()))


def commands(actual, target, actions):
    def squares(x):
        return np.stack([x[:, :, 4:12, left:left+8] for left in (8, 18, 28, 38, 48)], axis=2)

    patches = squares(actual)
    lit = actions != b"?"
    chosen = square_check.decode(patches)
    totals = patches.sum((1, 3, 4))
    # The midpoint between a bright and an unlit patch is 114.375 gray.
    bright = totals.max(1)*8 >= 915*256
    ties = (totals == totals.max(1, keepdims=True)).sum(1) > 1
    rows = np.flatnonzero(lit)
    cols = (actions[rows, None] == square_check.CODES).argmax(1)
    error = np.abs(patches[rows, :, cols].astype(np.int16)-squares(target)[rows, :, cols])
    return dict(lit=int(lit.sum()), unlit=int((~lit).sum()), false_positive=int((~lit & bright).sum()),
                lit_ties=int((lit & ties).sum()), lit_below_threshold=int((lit & ~bright).sum()),
                command_correct=int((chosen[lit] == actions[lit]).sum()),
                command_mae=float(error.mean()) if error.size else None)


def recount(frames, target, starts, actions):
    before, after = target.astype(np.int16), frames.astype(np.int16)
    error = after-before
    tile_mask = (cells(before) != 37).any(axis=(-2, -1))
    obj = np.abs(cells(error)[tile_mask])
    panel = error[:, :, 16:64, 8:56]
    original = before[:, :, 16:64, 8:56]
    edges = total = 0
    for axis in (-1, -2):
        mask = np.abs(np.diff(original, axis=axis)) >= 64
        edges += int(mask.sum())
        total += int(np.abs(np.diff(panel, axis=axis))[mask].sum())
    return dict(clips=len(frames), frames=4*len(frames),
                pixel_mae=float(np.abs(error).mean()), board_mae=float(np.abs(panel).mean()),
                object_mae=float(obj.mean()), object_pixels=obj.size, edges=edges, edge_mae=total/edges,
                **objects(starts, cells(after)), **commands(frames, target, actions))


def check_scores(actual, data, row):
    """Recount each group separately as well as all 1,224 clips."""
    for label in (*GROUPS, None):
        take = slice(None) if label is None else data["group"] == label.encode()
        expected = recount(actual[take], data["target"][take], data["starts"][take], data["actions"][take])
        recorded = row if label is None else row["groups"][label]
        for name, value in expected.items():
            require(recorded[name] == value, f"Different {label} {name}: {recorded[name]} vs {value}")


def weights(folder, arm, tick, model):
    record = torch.load(folder/f"vision_{tick}.pt", map_location="cpu", weights_only=True)
    state = record.pop("state")
    require(record == dict(tick=tick, model=model.cfg, arm=arm, source=shared_vision.SHA256),
            "Changed checkpoint metadata")
    require(all(torch.isfinite(p).all() for p in state.values()), "Nonfinite visual weights")
    model.load_state_dict(state, strict=True)


@torch.inference_mode()
def replay(model, inputs, frames):
    """Use the first and last examples of every scene and command condition."""
    ids = np.array([0, 179, 180, 539, 540, 611])
    rows = np.r_[ids, ids+612]
    batch = torch.from_numpy(inputs[rows])
    code = model.codes(batch)
    require(tuple(code.shape) == (len(rows), 1, 64, 4, 4), "Different latent shape")
    pixels = (model.paint(code)*255).round().clamp(0, 255).numpy()
    error = np.abs(pixels-frames[rows])
    # CPU and GPU convolution arithmetic can round to adjacent 8-bit values.
    require(error.max() <= 1, "Different CPU reconstruction")
    return len(rows), float(error.max()), float(error.mean())


def reconstructions(out, vision, data):
    rows = json.loads((out/"summary.json").read_text())["arms"]
    originals = shared_vision.load("cpu", folder=vision)
    require(not originals.training and not any(p.requires_grad for p in originals.parameters()),
            "Shared codec is trainable")
    schedule = {"Shared": (0,), **{arm: TICKS for arm in ARMS}}
    expected = {f"{arm}_{t}_{k}.npz" for arm, ticks in schedule.items() for t in ticks for k in SIGMA}
    require({p.name for p in (out/"recon").glob("*.npz")} == expected, "Wrong reconstruction files")
    for k in SIGMA:
        check_scores(data[k], data, rows["Input"]["0"][str(k)])
    total, worst_pixel, worst_mean = 0, 0., 0.
    for name, ticks in schedule.items():
        if name != "Shared":
            folder = out/name
            losses = np.load(folder/"losses.npy", allow_pickle=False)
            array(losses, (END,), np.float32, "training loss")
            require(np.isfinite(losses).all() and losses.min() >= 0, "Invalid training loss")
        for t in ticks:
            if name != "Shared":
                weights(folder, name, t, originals)
                if t == END:
                    optimizer(folder, originals)
            for k in SIGMA:
                with np.load(out/"recon"/f"{name}_{t}_{k}.npz", allow_pickle=False) as f:
                    require(f.files == ["frames"], "Wrong reconstruction fields")
                    frames = array(f["frames"], SHAPE, np.uint8, "decoded frames")
                count, maximum, mean = replay(originals, data[k], frames)
                total += count
                worst_pixel, worst_mean = max(maximum, worst_pixel), max(mean, worst_mean)
                if t in (0, 12000, END):
                    check_scores(frames, data, rows[name][str(t)][str(k)])
                del frames
        print(name, "matched sharpness, placement and command scores at every final noise level.", flush=True)
    print("Replayed", total, "clips on CPU. Worst pixel and batch mean differences",
          worst_pixel, worst_mean, flush=True)


def schedule(out, starts):
    with np.load(out/"schedule.npz", allow_pickle=False) as f:
        require(set(f.files) == {"pool", "order", "commands", "lights", "sigma"}, "Wrong schedule fields")
        pool = f["pool"]
        check_pool(pool, starts)
        require(np.array_equal(np.lexsort(pool.T[::-1]), np.arange(len(pool))), "Wrong pool order")
        # Derive four strata by counting equal coordinates and the missing-obstacle marker.
        c, g, b = pool.T
        bins = 2*(c == g)+(b >= 0)
        rng = np.random.default_rng(45201)
        expected = np.empty((END, 2, 24), np.int32)
        lo = 0
        for category, count in enumerate((6, 14, 2, 2)):
            ids = np.flatnonzero(bins == category)
            draws = rng.integers(len(ids), size=(END, 2, count))
            expected[:, :, lo:lo+count] = ids[draws]
            lo += count
        exact(f["order"], expected.reshape(END, 48), "training schedule")
        commands = np.column_stack([np.full((END, 24), -1, np.int8),
                                    rng.integers(5, size=(END, 24), dtype=np.int8)])
        exact(f["commands"], commands, "training commands")
        lights = rng.integers(32768, size=(END, 48), dtype=np.int32)
        exact(f["lights"], lights, "training light indexes")
        sigma = (5+45*rng.random((END, 48))).astype(np.float32)
        sigma[rng.random(sigma.shape) < .25] = 0
        exact(f["sigma"], sigma, "training noise levels")
    print("Matched", len(pool), "eligible layouts and", expected.size, "scheduled training clips.",
          int((sigma == 0).sum()), "unperturbed Denoise inputs. No test overlap.", flush=True)


def optimizer(folder, model):
    state = torch.load(folder/f"optimizer_{END}.pt", map_location="cpu", weights_only=True)
    group, = state["param_groups"]
    ids = group["params"]
    require(group["lr"] == .0001 and group["weight_decay"] == 0 and
            group["betas"] == (.9, .999) and len(set(ids)) == len(ids) and
            set(ids) == set(state["state"]), "Invalid final optimizer")
    for idx, p in zip(ids, model.parameters(), strict=True):
        moments = state["state"][idx]
        require(moments["step"].item() == END, "Wrong Adam age")
        for k in ("exp_avg", "exp_avg_sq"):
            x = moments[k]
            require(x.shape == p.shape and x.dtype == p.dtype and torch.isfinite(x).all().item(),
                    "Bad optimizer moment")
        require(moments["exp_avg_sq"].min().item() >= 0, "Negative second moment")


def verify(out, vision):
    data = samples(out)
    schedule(out, data["starts"])
    info = json.loads((out/"training.json").read_text())
    expected = dict(source=shared_vision.SHA256, arms=list(ARMS), steps=list(TICKS), batch=48,
                    seed=45201, sigma_seed=45203)
    require(all(info[k] == v for k, v in expected.items()) and "3090" in info["gpu"],
            "Unexpected training settings")
    reconstructions(out, vision, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "vision"):
        parser.add_argument("--"+arg, type=Path, required=True)
    verify(**vars(parser.parse_args()))
