"""Task 00426. Verify training observations, sampled Adam updates and the branch at 100k."""
import argparse
from pathlib import Path

import numpy as np
import torch

import command_verify as Q
from command_verify import C, R, V, digest, prior, read_json, require

ARMS = ("Ordinary", "Slow", "Random", "Thirty", "Fresh")
SEED = 42601
N = 36*36


def schedule(arm):
    """The four full lives use the rate comparison. Fresh reuses the short switch schedule."""
    require(arm in ARMS, "Unexpected training arm")
    return 408 if arm == "Fresh" else 410


def boards():
    """Independent cursor renderer with all indicators off, in cursor-major order."""
    table = C.render().reshape(N, 64, 64)
    for left in (8, 18, 28, 38, 48):
        table[:, 4:12, left:left+8] = 48
    return table


def lights(count, batch=1024):
    """Invert independent pixel permutations. Rank 0 through 47 is bright."""
    rng = np.random.default_rng(SEED)
    result = np.empty((count, 4, 8, 8), np.uint8)
    cells = np.arange(64, dtype=np.uint8)
    for start in range(0, count, batch):
        group = result[start:start+batch]
        order = rng.permuted(np.broadcast_to(cells, (len(group)*4, 64)), axis=1)
        ranks = order.argsort(axis=1).reshape(group.shape)
        group[:] = np.where(ranks < 48, 225, 48)
    return result


def indices(commands):
    """Command clips belong to specific decisions. Past clips must retain their original masks."""
    # vm-00407 IDs encode unmarked observations below N and command + old board above it.
    # There are four old-board / outcome pairs in a 32-frame window. Reset padding is unlit.
    n = len(commands)
    C.array(commands, (n, 8), np.int64, "teacher clips")
    require((commands >= 0).all() and (commands < 6*N).all() and
            (commands[:, 1::2] < N).all() and (commands[:, 6] >= N).all(),
            "Bad teacher command order")
    expected = commands.copy()
    row, col = np.nonzero(commands >= N)
    decision = row-3+col//2
    require(decision.min() >= 0 and np.array_equal(commands[decision, 6], commands[row, col]),
            "Command clip from a different decision")
    expected[row, col] = N+decision
    return expected


def render(decision, commands, table, signals):
    """Draw one 24+8 training window directly from old-style teacher contexts."""
    row = commands[decision]
    frames = np.repeat(table[row % N], 4, axis=0)
    for clip in np.flatnonzero(row >= N):
        left = 8+10*(row[clip]//N-1)
        frames[4*clip:4*clip+4, 4:12, left:left+8] = signals[decision-3+clip//2]
    return frames


def inputs(out, parent, files, million, arm, info):
    original = read_json(R.verified(parent, files, "info.json"))
    # The short branch still has the full 12k return sequence in its input inventory.
    first, last = Q.check_demos(out, R.verified(parent, files, "demos.npz"), 410, info)
    require(digest(first) == original["first"] and digest(last[:500]) == original["last"],
            "Different teacher demonstrations")
    commands = np.vstack((first, last))
    table, signals = boards(), lights(len(commands))
    require(digest(table) == info["book"], "Different unlit boards")
    require(digest(signals) == info["lights"], "Different random signal pixels")
    require(digest(indices(commands)) == info["ids"], "Different GPU training clips")
    tail = render(99999, commands, table, signals)
    tape = V.motion(million, tail)
    require(tape.shape == (200031, 64, 64) and digest(tape) == info["motion"],
            "Different cursor tail or Discs and Breakout sequence")
    clips = {}
    for t in Q.REPLAY[schedule(arm)]:
        if 100000 < t <= 300000:
            clips[t] = Q.window(t, arm, None, None, None, tape)
        else:
            i = t-1 if t <= 100000 else t-200001
            clips[t] = render(i, commands, table, signals)
    return clips


def metadata(folder, codec, device):
    arm = folder.name
    plan = schedule(arm)
    info = read_json(folder/"info.json")
    expected = dict(number=411, arm=arm, initial=R.INITIAL[0], resumed=Q.START[plan],
                    model=codec.cfg, width=R.WIDTH, k=Q.SPARSE.get(arm, R.WIDTH), lr=Q.rate(arm),
                    seed=41801, light_seed=SEED, frames=R.FRAMES, vision=V.shared_vision.SHA256,
                    saves=list(Q.SAVES[plan]), optimizer=list(Q.AUDIT[plan]))
    for key, value in expected.items():
        require(info[key] == value, f"Wrong square training metadata: {key}")
    if device.type == "cuda":
        card = "3090" if arm == "Slow" else "4090"
        require(info["device"] == torch.cuda.get_device_name(device) and card in info["device"]
                and info["torch"] == str(torch.__version__) and info["cuda"] == torch.version.cuda,
                "Different training environment")
    for path, pattern, names in (
            (folder/"weights", "*.npy", {f"{t}.npy" for t in Q.SAVES[plan]}),
            (folder, "state_*.json", {f"state_{t}.json" for t in Q.SAVES[plan]}),
            (folder/"optimizer", "*.npz", {f"{t}.npz" for t in Q.AUDIT[plan]})):
        require({p.name for p in path.glob(pattern)} == names, f"Unexpected files in {path}")
    return info


def check_branch(folder):
    """Match the complete dense 100k state to Ordinary and authenticate every Fresh save."""
    original = folder.parent/"Ordinary"
    start = Q.START[408]
    parent = Q.optimizer(original, start)
    copied = Q.optimizer(folder, start)
    for key in ("weights", "m", "v", "steps"):
        R.exact(copied[key], parent[key], f"Ordinary branch {key}")
    for path, ticks in ((original, (start,)), (folder, Q.SAVES[408])):
        for t in ticks:
            weights = np.load(path/"weights"/f"{t}.npy", allow_pickle=False)
            prior.array(weights, (R.WIDTH,), np.float32, "predictor")
            meta = read_json(path/f"state_{t}.json")
            require(meta == dict(tick=t, steps=t, sha256=digest(weights)), f"Wrong snapshot at {t}")
            if t in Q.AUDIT[408]:
                R.exact(weights, Q.optimizer(path, t)["weights"], f"optimizer snapshot at {t}")


def run(out, arm, vision, discs, million, parent):
    files = R.manifest(parent, Q.PARENT)
    folder, plan = out/arm, schedule(arm)
    require(digest((discs/"Run/972000.pt").read_bytes()) ==
            "e0bac0fc197b34fd6ca1651a0172bc9f863097c7a85f64c5b385cb41c451ea48"
            and digest(V.checkpoint(discs/"Run", 972000, "Pixels")["weights"].numpy()) == R.INITIAL[0],
            "Wrong P1 archive")
    codec, net = V.initial(vision, "cuda")
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    net.requires_grad_(True)
    device = next(net.parameters()).device
    info = metadata(folder, codec, device)
    clips = inputs(out, parent, files, million, arm, info)
    rows = Q.trace(folder, Q.START[plan], Q.SAVES[plan][-1])
    if arm == "Fresh":
        check_branch(folder)
    else:
        Q.compare_parent(folder, plan, parent, files, rows)
    if arm in Q.SPARSE:
        Q.masks(folder, rows, device)
    for t in Q.REPLAY[plan]:
        old, new = Q.optimizer(folder, t-1), Q.optimizer(folder, t)
        errors = Q.replay(old, new, arm, clips[t], rows[t-1-Q.START[plan]], codec, net)
        print(arm, t, "matched both losses, selection and reference Adam. Max errors", errors,
              flush=True)
    V.check_base(codec, frozen)
    print(arm, "matched initialization, frozen vision, teacher windows, random signals,",
          "held-out exclusion, motion and", len(rows), "updates,", len(Q.SAVES[plan]),
          "predictors,", len(Q.AUDIT[plan]), "optimizer states.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    for key in ("out", "vision", "discs", "million", "parent"):
        parser.add_argument("--"+key, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    run(**vars(parser.parse_args()))
