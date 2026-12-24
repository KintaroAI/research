"""Task 00438. Rebuild teaching clips from vm-00411 and audit the demonstration updates."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

import command_verify as Q
from command_verify import C, R, V, digest, prior, read_json, require
from cursorblock_check import render
from cursorblock_verify import RESERVED
from selfplay_verify import PARENT, WIDTH
import square_verify as S

N = 100000
SAVES = (0, 1, 5, 6, 50000, N-1, N)
REPLAY = (1, 6, N)


def choices(c, g, previous):
    """Trace back from the goal through the turn on the horizontal-first route."""
    y, x = divmod(c, 6)
    r, s = divmod(g, 6)
    forbidden = {previous}
    forbidden.update(6*i+s for i in range(min(y, r), max(y, r)+1))
    forbidden.update(6*y+i for i in range(min(x, s), max(x, s)+1))
    return [b for b in range(36) if b not in forbidden and (g, b) not in RESERVED]


def blocks(rows):
    """Generate replacements at clicks, including the outcome before the next reset."""
    rng = np.random.default_rng(43801)
    result = np.empty((len(rows), 2), np.uint8)
    block = -1
    for i, (c, goal, target, reset) in enumerate(rows.tolist()):
        if reset:
            block = rng.choice(choices(c, goal, block))
        result[i, 0] = block
        if c == goal:
            block = rng.choice(choices(c, target, block))
        result[i, 1] = block
    return result


def indices(resets):
    """Replace any history preceding a reset by unlit clips of its initial board."""
    n = len(resets)
    start = np.maximum.accumulate(np.arange(n)*resets)
    origin = np.arange(n)[:, None]+np.arange(-3, 1)
    ids = np.stack((origin, n+origin), axis=2)
    return np.where((origin < start[:, None])[:, :, None], 2*n+start[:, None, None],
                    ids).reshape(n, 8)


def pixels(rows, tiles, masks, ids, replay, batch=512):
    """Hash every teaching pixel in clip order. Retain only windows needed for replay."""
    n = len(rows)
    c, g, after, _ = rows.astype(np.int64).T
    action = C.teacher(c, g)
    old = np.column_stack((c, g, tiles[:, 0]))
    new = np.column_stack((C.move(c, action), after, tiles[:, 1]))
    for state in (old, new):
        cursor, goal, block = state.T
        require(((cursor != block) & (goal != block) & ((goal ^ 1) != block) &
                 ((6*((goal//6) ^ 1)+goal % 6) != block)).all(),
                "Obstacle on demonstration path or reserved target and obstacle")
    require(np.array_equal(old[1:][rows[1:, 3] == 0], new[:-1][rows[1:, 3] == 0]),
            "Broken practice continuity")
    images = S.boards().reshape(36, 36, 64, 64)
    sha = hashlib.sha256()
    needed = np.unique(ids[np.asarray(replay)-1])
    saved = {}
    for group, states in enumerate((old, new, old)):
        for i in range(0, n, batch):
            sl = slice(i, i+batch)
            clips = np.repeat(render(images, states[sl])[:, None], 4, axis=1)
            if group == 0:
                for x, code in zip(range(8, 49, 10), b"UDLRC", strict=True):
                    on = action[sl] == bytes([code])
                    clips[on, :, 4:12, x:x+8] = masks[sl][on]
            sha.update(clips)
            left = group*n+i
            for j in needed[(needed >= left) & (needed < left+len(clips))]:
                saved[j] = clips[j-left].copy()
    windows = {t: np.concatenate([saved[j] for j in ids[t-1]]) for t in replay}
    return sha.hexdigest(), windows


def inputs(folder, parent, files, info):
    original = read_json(R.verified(parent, files, "Ordinary/info.json"))
    with np.load(R.verified(parent, files, "demos.npz"), allow_pickle=False) as src:
        teach = C.array(src["teach"], (N, 4), np.uint8, "demonstrations")
        returning = C.array(src["return"], (12000, 4), np.uint8, "old return sequence")
    starts, legal = C.trials()
    C.check_layouts(starts)
    C.demonstration(teach, 42202, starts, legal)
    old, tail = V.build(teach), V.build(returning)
    lights = S.lights(N+len(tail))
    require(original["initial"] == R.INITIAL[0] and original["vision"] == V.shared_vision.SHA256
            and original["lr"] == 3.e-5 and original["light_seed"] == 42601
            and original["book"] == digest(S.boards()) and original["first"] == digest(old)
            and original["ids"] == digest(S.indices(np.vstack((old, tail))))
            and original["lights"] == digest(lights), "Changed vm411 inputs")
    tiles = blocks(teach)
    with np.load(folder/"demos.npz", allow_pickle=False) as data:
        require(set(data.files) == {"teach", "blocks"}, "Wrong demonstration fields")
        R.exact(data["teach"], teach, "vm411 demonstration sequence")
        R.exact(data["blocks"], tiles, "demonstration obstacle sequence")
    ids = indices(teach[:, 3])
    require(info["ids"] == digest(ids) and info["lights"] == digest(lights[:N]),
            "Changed practice windows or command lights")
    checksum, windows = pixels(teach, tiles, lights[:N], ids, REPLAY)
    require(info["clips"] == checksum, "Changed practice pixels")
    print("Matched all", N, "demonstrations,", len(ids), "windows and", 3*N, "clips", flush=True)
    return windows


def records(folder, device):
    info = read_json(folder/"info.json")
    settings = dict(number=423, parent=PARENT, vision=V.shared_vision.SHA256,
                    seed=43801, light_seed=42601, updates=N, lr=3.e-5, width=WIDTH,
                    saves=list(SAVES), device=device)
    require(all(info[k] == value for k, value in settings.items()), "Changed practice settings")
    for part, ext in (("weights", "npy"), ("optimizer", "npz")):
        require({p.name for p in (folder/part).glob("*."+ext)} == {f"{t}.{ext}" for t in SAVES},
                "Wrong practice snapshot schedule")
    return info


def run(out, parent, vision):
    torch.use_deterministic_algorithms(True)
    device = torch.cuda.get_device_name()
    require("4090" in device, "Use the original training device")
    folder = out/"practice"
    files = R.manifest(parent, PARENT)
    info = records(folder, device)
    windows = inputs(folder, parent, files, info)
    rows = Q.trace(folder, 0, N)
    R.verified(parent, files, "Ordinary/optimizer/0.npz")
    source = V.optimizer(parent/"Ordinary", 0)
    vector = np.load(R.verified(parent, files, "Ordinary/weights/0.npy"), allow_pickle=False)
    R.exact(source["weights"], vector, "vm411 initial predictor")
    require(not source["m"].any() and not source["v"].any() and digest(vector) == R.INITIAL[0],
            "Wrong vm411 starting state")
    codec, net = V.initial(vision, "cuda")
    net.requires_grad_(True)
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    previous = None
    hashes = set()
    for t in SAVES:
        state = V.optimizer(folder, t)
        weights = np.load(folder/f"weights/{t}.npy", allow_pickle=False)
        prior.array(weights, (WIDTH,), np.float32, "practice predictor")
        R.exact(state["weights"], weights, f"practice predictor at {t}")
        hashes.add(digest(weights))
        if t == 0:
            for k in ("weights", "m", "v", "steps"):
                R.exact(state[k], source[k], "vm411 initial "+k)
        if t in REPLAY:
            errors = Q.replay(previous, state, "Ordinary", windows[t], rows[t-1], codec, net)
            print(t, "matched practice losses and Adam. Maximum errors", errors, flush=True)
        previous = state
    require(len(hashes) == len(SAVES), "Repeated practice checkpoints")
    V.check_base(codec, frozen)
    print("Verified initial state, frozen vision,", len(rows), "trace entries and",
          len(SAVES), "practice predictors and optimizer states", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
