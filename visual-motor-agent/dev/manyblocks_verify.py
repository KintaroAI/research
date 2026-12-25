"""Task 00454. Independently reconstruct the varied obstacle tests and audit the frozen readouts."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import boardvision_verify as prior
import cursor_check
from cursor_check import array, require
from ratecontrol_check import exact, manifest, verified
import shared_vision
import square_check
import visionloop_verify as loop

SHAPE = (1584, 4, 64, 64)
SIGMAS = (0, 12, 25)
TICKS = (500, 3000, 6000, 12000, 20000, 30000, 40000)
PASSES = (1, 2, 10, 100, 1000)


def classify(tiles):
    """Use improvement over a blank tile under squared error. Keep tied tiles separate."""
    y, x = np.mgrid[-3:4, -3:4]
    cross = ((x == 0) & (abs(y) <= 2)) | ((y == 0) & (abs(x) <= 2))
    ring = (6 <= x*x+y*y) & (x*x+y*y <= 12)

    def gain(mask, level):
        total = tiles[..., mask].sum(-1, dtype=np.int32)
        return (level-37)*(2*total-int(mask.sum())*(level+37))

    cur, goal = gain(cross, 168), gain(ring, 246)
    block = gain(np.ones_like(cross), 122)
    values = np.stack((np.zeros_like(cur), cur, goal, cur+goal, block), axis=-1)
    best = values.max(-1, keepdims=True)
    return np.where((values == best).sum(-1) > 1, 5, values.argmax(-1))


def objects(starts, frames):
    labels = classify(prior.cells(frames))
    tied = (labels == 5).any(-1)
    cells = np.arange(36)
    cursor = starts[:, 0, None] == cells
    goal = starts[:, 1, None] == cells
    blocks = (starts[:, 2:, None] == cells).any(1)
    found = labels == 4
    kept, extra = found & blocks[:, None], found & ~blocks[:, None]
    same = (labels == labels[:, :1]).all(1)
    changes = {"blocks_to_"+name: (blocks & same & (labels[:, 0] == k)).sum(1)
               for k, name in enumerate(("empty", "cursor", "goal", "both", "block", "tie")) if k != 4}
    matched = {}
    for name, truth, seen in (("cursor", cursor, (labels == 1) | (labels == 3)),
                              ("goal", goal, (labels == 2) | (labels == 3)),
                              ("block", blocks, found)):
        matched[name] = ~tied & (truth[:, None] == seen).all(-1)
    matched["exact"] = matched["cursor"] & matched["goal"] & matched["block"]
    return dict(**changes, blocks_mixed=(blocks & ~same).sum(1), tied_frames=tied.sum(1),
                block_tiles=blocks.sum(1), block_tile_frames=4*blocks.sum(1),
                kept_blocks=kept.all(1).sum(1), extra_blocks=extra.any(1).sum(1),
                kept_block_frames=kept.sum((1, 2)), extra_block_frames=extra.sum((1, 2)),
                **{k+"_frames": m.sum(1) for k, m in matched.items()},
                **{k+"_clips": m.all(1) for k, m in matched.items()})


def commands(actions, frames, target):
    def patches(images):
        return np.stack([images[:, :, 4:12, x:x+8] for x in range(8, 49, 10)], axis=2)

    actual = patches(frames)
    votes = actual.sum((1, 3, 4), dtype=np.int32)
    top = votes.max(1)
    lit = actions != b"?"
    bright = top*8 >= 915*256
    error = np.abs(actual.astype(np.int16)-patches(target)).sum((1, 3, 4))
    return dict(command_correct=lit & (square_check.decode(actual) == actions),
                lit=lit, unlit=~lit, lit_ties=lit & ((votes == top[:, None]).sum(1) > 1),
                false_positive=~lit & bright, lit_below_threshold=lit & ~bright,
                command_error=(error*(actions[:, None] == square_check.CODES)).sum(1))


def readout(frames, data):
    target = data["target"]
    delta = frames.astype(np.int16)-target
    cells = prior.cells(target)
    occupied = (cells != 37).any((-1, -2))
    tile_error = np.abs(prior.cells(delta)).sum((-1, -2))
    board = delta[..., 16:, 8:56]
    base = target[..., 16:, 8:56].astype(np.int16)
    edges, error = np.zeros((2, len(frames)), np.int64)
    for axis in (-1, -2):
        mask = np.abs(np.diff(base, axis=axis)) >= 64
        edges += mask.sum((1, 2, 3))
        error += (np.abs(np.diff(board, axis=axis))*mask).sum((1, 2, 3))
    return dict(pixel_error=np.abs(delta).sum((1, 2, 3)), board_error=np.abs(board).sum((1, 2, 3)),
                object_error=(occupied*tile_error).sum((1, 2)), object_pixels=49*occupied.sum((1, 2)),
                edges=edges, edge_error=error, **objects(data["starts"], frames),
                **commands(data["actions"], frames, target))


def aggregate(values, mask):
    row = {k: int(v[mask].sum()) for k, v in values.items()}
    n = int(mask.sum())
    row.update(clips=n, frames=4*n)
    for name, count in (("pixel", n*16384), ("board", n*9216), ("command", row["lit"]*256),
                        ("object", row["object_pixels"]), ("edge", row["edges"])):
        value = row.pop(name+"_error")
        row[name+"_mae"] = value/count if count else None
    return row


def subsets(row, data):
    yield row, np.ones(len(data["starts"]), bool)
    for k in range(11):
        yield row["by_count"][str(k)], data["counts"] == k


def check_saved(frames, data, row):
    values = readout(frames, data)
    for group, take in subsets(row, data):
        loop.compare(group, aggregate(values, take), "clip scores")
    return values


@torch.inference_mode()
def replay(model, images, output):
    """Sample distinct empty-command and overlapping lit clips at every count."""
    ids = np.arange(11)*72
    ids = np.r_[ids, ids+792+71]
    code = model.codes(torch.from_numpy(images[ids]))
    require(tuple(code.shape) == (22, 1, 64, 4, 4), "Changed latent grid")
    decoded = (model.paint(code)*255).round().clamp(0, 255).numpy()
    difference = np.abs(decoded-output[ids])
    require(difference.max() <= 1, "CPU reconstruction differs")
    return float(difference.max()), float(difference.mean())


def read(path):
    with np.load(path, allow_pickle=False) as f:
        require(f.files == ["frames"], "Wrong frame file")
        return array(f["frames"], SHAPE, np.uint8, "reconstruction")


def layouts(held):
    rng = np.random.default_rng(45404)
    pairs = np.vstack([held[rng.permutation(180)[:60]], [(g, g) for g in range(0, 36, 3)]])
    order = np.full((72, 12), -1, np.int16)
    order[:, :2] = pairs
    for i, (c, g) in enumerate(pairs):
        free = rng.permutation(sorted(set(range(36))-{int(c), int(g)}))
        if c == g:
            j = np.flatnonzero(free == (g ^ 1))[0]
            free[0], free[j] = free[j], free[0]
        order[i, 2:] = free[:10]
    counts = np.repeat(np.arange(11, dtype=np.uint8), 72)
    starts = np.tile(order, (11, 1))
    starts[:, 2:][np.arange(10) >= counts[:, None]] = -1
    return np.tile(starts, (2, 1)), np.tile(counts, 2)


def render(starts, commands, lights):
    images = square_check.render()
    boards = images[starts[:, 0], starts[:, 1]]
    for board, blocks in zip(boards, starts[:, 2:], strict=True):
        for cell in blocks[blocks >= 0]:
            y, x = divmod(int(cell), 6)
            board[17+8*y:24+8*y, 9+8*x:16+8*x] = 122
    clips = np.repeat(boards[:, None], 4, axis=1)
    for i in np.flatnonzero(commands >= 0):
        x = 8+10*int(commands[i])
        clips[i, :, 4:12, x:x+8] = lights[i]
    return clips


def patterns(n, seed):
    rng = np.random.default_rng(seed)
    lamps = np.full((4*n, 64), 48, np.uint8)
    for frame in lamps:
        frame[rng.permutation(64)[:48]] = 225
    return lamps.reshape(n, 4, 8, 8)


def samples(out, held):
    starts, counts = layouts(held)
    codes = np.random.default_rng(45405).permutation(np.arange(72) % 5)
    ids = np.r_[np.full(792, -1), np.tile(codes, 11)]
    lamps = np.tile(patterns(72, 45406), (22, 1, 1, 1))
    target = render(starts, ids, lamps)
    actions = np.where(ids == -1, b"?", square_check.CODES[ids])
    rng = np.random.default_rng(45407)
    z = rng.standard_normal((2, 72, 4, 64, 64), dtype=np.float32)
    noise = np.tile(z, (1, 11, 1, 1, 1)).reshape(SHAPE)
    data = dict(starts=starts, counts=counts, actions=actions, target=target)
    with np.load(out/"samples.npz", allow_pickle=False) as f:
        require(set(f.files) == {*data, *(f"input_{s}" for s in SIGMAS)}, "Wrong probe fields")
        for key, value in data.items():
            exact(f[key], value, "probe "+key)
        for sigma in SIGMAS:
            data[sigma] = (target+noise*sigma).round().clip(0, 255).astype(np.uint8)
            exact(f[f"input_{sigma}"], data[sigma], f"input {sigma}")
    print("Matched 1,584 probes, nested obstacles, lights and all noise conditions.", flush=True)
    return data


def check_layouts(starts, counts, held):
    """Enforce the split by cursor-goal pair, independent of obstacle ordering."""
    forbidden = np.zeros((36, 36), bool)
    forbidden[tuple(held.T)] = True
    overlap = np.arange(0, 36, 3)
    forbidden[overlap, overlap] = True
    c, g = starts[..., 0], starts[..., 1]
    require(starts.max() < 36 and min(c.min(), g.min()) >= 0, "Invalid coordinates")
    require(not forbidden[c, g].any(), "Training includes held pair")
    require(((c == g) == (np.arange(48) % 24 >= 20)).all(), "Wrong number of overlaps")
    blocks = starts[..., 2:]
    used = np.arange(10) < counts[..., None]
    require(counts.max() <= 10 and (blocks[~used] == -1).all() and (blocks[used] >= 0).all(),
            "Invalid obstacle count or padding")
    require(not ((blocks == c[..., None]) | (blocks == g[..., None])).any(), "Occupied obstacle")
    ordered = np.sort(blocks, axis=-1)
    require(not ((np.diff(ordered, axis=-1) == 0) & (ordered[..., 1:] >= 0)).any(), "Duplicate obstacle")
    single = counts == 1
    reserved = (blocks[..., 0] == (g ^ 1)) | (blocks[..., 0] == 6*((g//6) ^ 1)+g % 6)
    require(not (single & reserved).any(), "Reserved one-obstacle probe")


def histories(row, data, t, good, tick):
    lit = data["actions"] != b"?"
    for result, take in subsets(row, data):
        i = tick-1
        n = int(take.sum())
        expected = dict(fixed=int((t["change"][i, take] == 0).sum()),
                        two_cycle=int(t["two_cycle"][i, take].sum()),
                        change_mae=int(t["change"][i, take].sum())/(n*16384),
                        board_change_mae=int(t["board_change"][i, take].sum())/(n*9216))
        loop.compare(result, expected, f"feedback pass {tick}")
        for name in ("board", "cursor", "goal", "block", "command", "joint", "lit", "unlit"):
            if name in ("lit", "unlit"):
                selected = take & (lit if name == "lit" else ~lit)
                cohort = good["command"][:tick, selected]
            else:
                cohort = good[name][:tick, take]
            loop.compare(result["history"][name], loop.history(cohort), f"feedback {tick} {name}")


def feedback(out, arm, sigma, model, first, data, summary, checks):
    rows = summary["loops"][arm][str(sigma)]
    with np.load(out/f"trace_{arm}_{sigma}.npz", allow_pickle=False) as f:
        t = dict(f)
    require(t["exact_frames"].shape == (1000, SHAPE[0]), "Wrong feedback dimensions")
    lit = data["actions"] != b"?"
    loop.check_trace(t, data["target"], data[sigma], lit)
    good = loop.cohorts(t, lit)
    loop.compare(summary["decision"][arm]["stability"][str(sigma)], loop.decision(good, lit), "stability")
    previous = data[sigma]
    last = 0
    for tick in PASSES:
        row = rows[str(tick)]
        frames = first if tick == 1 else read(out/f"loop/{arm}_{sigma}_{tick}.npz")
        values = check_saved(frames, data, row)
        for key in (*loop.COUNTS, *loop.FLAGS[:3], *loop.DISTANCES[:2]):
            require(np.array_equal(values[key], t[key][tick-1]), f"{arm} trace changed at {tick} {key}")
        histories(row, data, t, good, tick)
        if tick <= 2:
            loop.transition(frames, previous, None if tick == 1 else data[sigma],
                            t["change"][tick-1], t["board_change"][tick-1], t["two_cycle"][tick-1])
            if tick == 2:
                checks.append(replay(model, previous, frames))
        else:
            # All gaps after the second pass are even. A two-cycle or a fixed point must repeat.
            fixed = (t["change"][last-1] == 0) | t["two_cycle"][last-1]
            require(np.array_equal(previous[fixed], frames[fixed]), "Broken repeated feedback")
        previous, last = frames, tick
    print(arm, sigma, "matched all saved feedback scores, changes and object histories", flush=True)
    return loop.history(good["board"])


def check_optimizer(folder, model):
    losses = np.load(folder/"losses.npy", allow_pickle=False)
    array(losses, (TICKS[-1],), np.float32, "losses")
    require(np.isfinite(losses).all() and losses.min() >= 0, "Invalid training loss")
    state = torch.load(folder/"optimizer_40000.pt", map_location="cpu", weights_only=True)
    group, = state["param_groups"]
    ids = group["params"]
    require(group["lr"] == .0001 and group["weight_decay"] == 0 and group["betas"] == (.9, .999)
            and len(set(ids)) == len(ids) and set(ids) == set(state["state"]), "Wrong optimizer settings")
    for idx, weight in zip(ids, model.parameters(), strict=True):
        moments = state["state"][idx]
        require(moments["step"].item() == 40000, "Wrong optimizer age")
        for name in ("exp_avg", "exp_avg_sq"):
            value = moments[name]
            require(value.shape == weight.shape and value.dtype == weight.dtype and torch.isfinite(value).all(),
                    "Bad AdamW moment")
        require(moments["exp_avg_sq"].min() >= 0, "Invalid second moment")


def verify(out, parent, vision):
    from manyblocks import ARMS
    require(ARMS == ("Once",), "Wrong training arm")
    files = manifest(parent, loop.PARENT)
    verified(parent, files, "Denoise/vision_20000.pt")
    held = cursor_check.trials()[0][:180, :2]
    data = samples(out, held)
    prior_overlap(verified(parent, files, "schedule.npz"), data["starts"])
    schedule(out, held)
    info = json.loads((out/"training.json").read_text())
    loop.compare(info, dict(arms=list(ARMS), source=shared_vision.SHA256, seed=45401, sigma_seed=45403,
                            batch=48, steps=list(TICKS)), "training settings")
    summary = json.loads((out/"summary.json").read_text())
    loop.compare(summary, dict(number=439, threshold=114.375), "experiment")
    model = shared_vision.load("cpu", folder=vision)
    require(not model.training and not any(p.requires_grad for p in model.parameters()), "Unfrozen vision")
    for sigma in SIGMAS:
        check_saved(data[sigma], data, summary["arms"]["Input"]["0"][str(sigma)])
    checks, retention = [], {}
    for arm, ticks in (("Prior", (0,)), ("Once", TICKS)):
        passed = True
        retention[arm] = {}
        for tick in ticks:
            if arm == "Prior":
                prior.weights(parent/"Denoise", "Denoise", 20000, model)
            else:
                prior.weights(out/arm, arm, tick, model)
                if tick == ticks[-1]:
                    check_optimizer(out/arm, model)
            for sigma in SIGMAS:
                frames = read(out/f"recon/{arm}_{tick}_{sigma}.npz")
                checks.append(replay(model, data[sigma], frames))
                row = summary["arms"][arm][str(tick)][str(sigma)]
                values = check_saved(frames, data, row)
                if tick == ticks[-1] and sigma in (0, 25):
                    passed &= bool(values["exact_clips"].mean() >= .99 and
                                   values["command_correct"].sum() >= .99*values["lit"].sum())
                    retention[arm][sigma] = feedback(out, arm, sigma, model, frames, data, summary, checks)
        require(summary["decision"][arm]["first_pass"] == passed, "Incorrect clean or noisy decision")
    improved = True
    for sigma in (0, 25):
        old, new = retention["Prior"][sigma], retention["Once"][sigma]
        improved &= new["retained"]*old["initial"] > old["retained"]*new["initial"]
    require(summary["improved"] == improved, "Wrong feedback improvement")
    print("CPU replayed", len(checks)*22, "clips. Worst pixel and batch MAE", *np.max(checks, axis=0))


def check_draws(plan, held):
    """Rebuild the training schedule. Select valid permutation entries by cumulative rank."""
    require(set(plan) == {"starts", "commands", "counts", "lights", "sigma"}, "Wrong schedule fields")
    size = (40000, 48)
    starts = array(plan["starts"], (*size, 12), np.int16, "training coordinates")
    rng = np.random.default_rng(45401)
    legal = ~np.eye(36, dtype=bool)
    legal[tuple(held.T)] = False
    pairs = np.argwhere(legal)
    rows = rng.integers(len(pairs), size=(40000, 2, 20))
    separate = pairs[rows]
    overlap = np.flatnonzero(np.arange(36) % 3)
    aligned = overlap[rng.integers(len(overlap), size=(40000, 2, 4))]
    expected = np.concatenate((separate, np.stack((aligned, aligned), axis=-1)), axis=2)
    exact(starts[..., :2], expected.reshape(*size, 2).astype(np.int16), "training pairs")
    counts = rng.integers(11, size=size, dtype=np.uint8)
    exact(plan["counts"], counts, "obstacle counts")
    exact(plan["sigma"], rng.integers(26, size=size, dtype=np.uint8), "noise levels")
    ids = rng.integers(5, size=(40000, 24), dtype=np.int8)
    exact(plan["commands"], np.pad(ids, ((0, 0), (24, 0)), constant_values=-1), "training commands")
    exact(plan["lights"], rng.integers(32768, size=size, dtype=np.int32), "light indices")
    check_layouts(starts, counts, held)
    for i in range(0, size[0], 250):
        part = starts[i:i+250].reshape(-1, 12)
        c, g = part[:, 0:1], part[:, 1:2]
        n = counts[i:i+250].reshape(-1, 1)
        order = rng.permuted(np.tile(np.arange(36, dtype=np.int16), (len(part), 1)), axis=1)
        vertical = g + np.where(g//6 % 2 == 0, 6, -6)
        legal = (order != c) & (order != g)
        legal &= (n != 1) | ((order != (g ^ 1)) & (order != vertical))
        take = legal & (legal.cumsum(1, dtype=np.int16) <= n)
        exact(part[:, 2:][np.arange(10) < n], order[take], "random obstacles")


def check_noise(inputs, targets, sigma):
    """Audit the scale of sampled GPU noise. Use the positive tail away from saturation."""
    delta = inputs.astype(np.int16)-targets
    require(not delta[sigma == 0].any(), "Altered clean input")
    use = targets <= 122
    # The positive half of an unclipped centered Gaussian carries half its variance.
    squares = np.where(use & (delta > 0), delta, 0).astype(np.int32)**2
    estimate = np.sqrt(2*squares.sum((1, 2, 3))/use.sum((1, 2, 3)))
    require((np.abs(estimate-sigma) < .2+.08*sigma).all(), "Wrong sampled noise scale")


def schedule(out, held):
    with np.load(out/"schedule.npz", allow_pickle=False) as f:
        plan = dict(f)
    check_draws(plan, held)
    rows = np.array([1, 500, 24000, 24001, 40000], np.int64)
    with np.load(out/"audit.npz", allow_pickle=False) as f:
        exact(f["ticks"], rows, "sampled update clocks")
        targets = array(f["target"], (5, 48, 4, 64, 64), np.uint8, "sampled targets")
        inputs = array(f["inputs"], targets.shape, np.uint8, "sampled inputs")
    bank = patterns(32768, 45402)
    for i, j in enumerate(rows-1):
        clean = render(plan["starts"][j], plan["commands"][j], bank[plan["lights"][j]])
        exact(targets[i], clean, "sampled training target")
        check_noise(inputs[i], clean, plan["sigma"][j])
    print("Rebuilt all 1,920,000 training layouts, schedules and exclusions.",
          "Matched 240 example targets and checked sampled noise scales.", flush=True)


def prior_overlap(path, starts):
    """An overlap without obstacles was eligible in vm437. Check actual exposures."""
    with np.load(path, allow_pickle=False) as f:
        pool = f["pool"]
        usage = np.bincount(f["order"].ravel(), minlength=len(pool))
    counts = {tuple(row): n for row, n in zip(pool, usage, strict=True)}
    seen = np.array([counts.get(tuple(row[:3]), 0) if row[3] == -1 else 0 for row in starts])
    expected = (starts[:, 0] == starts[:, 1]) & (starts[:, 2] < 0)
    require(expected.sum() == 24 and np.array_equal(seen > 0, expected), "Unexpected vm437 overlap")
    print("vm437 saw 12 zero-obstacle overlap boards (24 probe clips),",
          int(seen[expected].min()), "to", int(seen.max()), "training clips per board.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent", "vision"):
        parser.add_argument("--"+name, type=Path, required=True)
    verify(**vars(parser.parse_args()))
