"""Task 00434. Check live actions and outcomes, pre-action predictions and sampled updates."""
import argparse
from pathlib import Path

import numpy as np
import torch

from command_verify import C, R, V, digest, prior, read_json, replay, require
from deepgrowth_verify import OLD as WIDTH, PARENT, trace, weight
from square_verify import boards

SEED, LIGHT_SEED, START, LENGTH = 43401, 43402, 100000, 100000
TICKS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 500, 2000, 6000, 10000, 25000, 50000, 75000, 100000)
AUDIT = (1, 2000, 2001, 50000, 99999, 100000)
REPLAY = (1, 2001, 100000)
COMMANDS = np.frombuffer(b"UDLRC?", dtype="S1")
LEFT = (8, 18, 28, 38, 48)


def decode(raw):
    """Compare sums without reducing the stored patch values to byte intensities."""
    prior.array(raw, (len(raw), 4, 5, 8, 8), np.float32, "command pixels")
    require(raw.min() >= 0 and raw.max() <= 1, "Invalid command range")
    sums = raw.sum(axis=(1, 3, 4), dtype=np.float64)
    unique = (sums == sums.max(axis=1, keepdims=True)).sum(axis=1) == 1
    return np.where(unique, COMMANDS[sums.argmax(axis=1)], b"?")


def simulate(actions, legal):
    """Regenerate the live boards from only the decoded decisions and legal pair list."""
    rng = np.random.default_rng(SEED)
    reset = np.zeros(len(actions), bool)
    before = np.empty((len(actions), 2), np.uint8)
    after = np.empty_like(before)
    pools = [legal[legal[:, 0] == cell, 1] for cell in range(36)]
    move = {command: C.move(np.arange(36), command) for command in COMMANDS}
    deadline = 0
    for i, command in enumerate(actions):
        if i == deadline:
            cursor, target = legal[rng.integers(len(legal))]
            reset[i] = True
            # Draw both follow-up targets at reset even if this episode times out.
            next_goal = pools[target][rng.integers(len(pools[target]))]
            final_goal = pools[next_goal][rng.integers(len(pools[next_goal]))]
            deadline, second = i+12, False
        before[i] = cursor, target
        cursor = move[command][cursor]
        if command == b"C" and cursor == target:
            target = final_goal if second else next_goal
            deadline = i+1 if second else i+13
            second = True
        after[i] = cursor, target
    return before, after, reset


def lights(count):
    rng = np.random.default_rng(LIGHT_SEED)
    signals = np.full((count*4, 64), 48, np.uint8)
    for frame in signals:
        frame[rng.permutation(64)[:48]] = 225
    return signals.reshape(count, 4, 8, 8)


def window(t, table, before, after, reset, raw, actions, signals):
    """Collect the previous three decisions and this feedback, clipping history at resets."""
    first = max(0, t-4)
    fresh = np.flatnonzero(reset[first:t])
    if fresh.size:
        first += fresh[-1]
    # Missing decisions are eight copies each of the unlit initial board.
    clip = np.empty((32, 64, 64), np.float32)
    pos = 32-8*(t-first)
    clip[:pos] = table[tuple(before[first])]
    for i in range(first, t):
        clip[pos:pos+4] = table[tuple(before[i])]
        if signals is None:
            for k, x in enumerate(LEFT):
                clip[pos:pos+4, 4:12, x:x+8] = raw[i, :, k]*np.float32(255)
        elif actions[i] != b"?":
            x = LEFT[np.flatnonzero(COMMANDS == actions[i]).item()]
            clip[pos:pos+4, 4:12, x:x+8] = signals[i]
        clip[pos+4:pos+8] = table[tuple(after[i])]
        pos += 8
    return clip


def stream(path, mode):
    starts, legal = C.trials()
    C.check_layouts(starts)
    with np.load(path, allow_pickle=False) as source:
        require(set(source) == {"before", "after", "actions", "squares", "reset"},
                "Unexpected live stream fields")
        raw = source["squares"]
        require(len(raw) == LENGTH, "Wrong number of live decisions")
        actions = decode(raw)
        before, after, reset = simulate(actions, legal)
        for name, value in (("actions", actions), ("before", before), ("after", after),
                            ("reset", reset)):
            R.exact(source[name], value, "live "+name)
    held = np.zeros((36, 36), bool)
    held[tuple(starts[:180, :2].T)] = True
    require(not held[tuple(before[reset].T)].any(), "Held live start")
    print("Checked", len(raw), "actions,", int(reset.sum()), "eligible starts. Held-pair visits",
          int(held[tuple(before.T)].sum()), "before,", int(held[tuple(after.T)].sum()), "after",
          flush=True)
    table = boards().reshape(36, 36, 64, 64)
    signals = None if mode == "Raw" else lights(LENGTH)
    return {t+1: (window(t+1, table, before, after, reset, raw, actions, signals), raw[t].copy())
            for t in sorted(set(TICKS) | set(AUDIT)) if t < LENGTH}


def inherited(parent):
    files = R.manifest(parent, PARENT)
    for name in ("info.json", f"weights/{START}.npy", f"optimizer/{START}.npz"):
        R.verified(parent, files, f"Ordinary/{name}")
    folder = parent/"Ordinary"
    old = read_json(folder/"info.json")
    require(old["lr"] == 3.e-5 and old["vision"] == V.shared_vision.SHA256 and
            old["book"] == digest(boards()), "Wrong previous observation or learning rule")
    state = V.optimizer(folder, START)
    R.exact(state["weights"], np.load(folder/f"weights/{START}.npy", allow_pickle=False),
            "vm411 optimizer and predictor")
    return state


def records(folder, device, mode):
    info = read_json(folder/"info.json")
    expected = dict(number=419, mode=mode, parent=PARENT, vision=V.shared_vision.SHA256, device=device,
                    lr=3.e-5, ticks=list(TICKS), seed=SEED, start=START, width=WIDTH, length=LENGTH)
    require(all(info[k] == v for k, v in expected.items()), "Different live settings")
    for sub, pattern, names in (("weights", "*.npy", {f"{t}.npy" for t in TICKS}),
                                ("", "state_*.json", {f"state_{t}.json" for t in TICKS}),
                                ("audit", "*.npz", {f"{t}.npz" for t in AUDIT})):
        require({p.name for p in (folder/sub).glob(pattern)} == names, "Wrong live save schedule")
    return trace(folder, LENGTH, WIDTH)


def optimizer(folder, t):
    with np.load(folder/f"audit/{t}.npz", allow_pickle=False) as data:
        row = dict(data)
    require(set(row) == {"weights", "m", "v"}, "Unexpected live optimizer fields")
    for name, x in row.items():
        prior.array(x, (WIDTH,), np.float32, name)
    require((row["v"] >= 0).all(), "Negative Adam second moment")
    # The per-coordinate clocks are inferred from dense updates and the parent state.
    return dict(row, steps=np.full(WIDTH, START+t, np.int32), mask=np.ones(WIDTH, bool))


@torch.no_grad()
def forecast(codec, net, vector, clip):
    device = next(net.parameters()).device
    torch.nn.utils.vector_to_parameters(torch.from_numpy(vector).to(device), net.parameters())
    z = codec.codes(torch.from_numpy(clip[None, :24]).to(device))
    frames = codec.paint(z[:, -1:]+net.ahead_block(z))[0, :4].detach().cpu().numpy()
    return np.stack([frames[:, 4:12, x:x+8] for x in LEFT], axis=1)


def audit(folder, initial, rows, clips, codec, net):
    previous = None
    for t in sorted(set(TICKS) | set(AUDIT)):
        state = initial if t == 0 else optimizer(folder, t) if t in AUDIT else None
        if t in TICKS:
            vector = weight(folder, t, WIDTH)
            if state is not None:
                R.exact(vector, state["weights"], f"live state at {t}")
        else:
            vector = state["weights"]
        if t in REPLAY:
            require(previous is not None and (previous["steps"] == START+t-1).all(),
                    "Missing pre-update optimizer")
            # Detached target pixels come from the stimulus and the real outcome.
            errors = replay(previous, state, "Live", clips[t][0], rows[t-1], codec, net)
            print(t, "matched detached losses and reference Adam. Max errors", errors, flush=True)
        if t < LENGTH:
            clip, expected = clips[t+1]
            R.exact(forecast(codec, net, vector, clip), expected, f"raw forecast at {t+1}")
        previous = state
    print("Verified", len(clips), "pre-action forecasts,", len(rows), "dense trace rows,",
          len(TICKS), "weight saves and", len(AUDIT), "optimizer snapshots", flush=True)


def run(out, parent, vision, mode):
    torch.use_deterministic_algorithms(True)
    device = torch.cuda.get_device_name()
    require("4090" in device, "Use original training device")
    folder = out/"Live"
    initial = inherited(parent)
    rows = records(folder, device, mode)
    clips = stream(folder/"stream.npz", mode)
    codec, net = V.initial(vision, "cuda")
    net.requires_grad_(True)
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    audit(folder, initial, rows, clips, codec, net)
    V.check_base(codec, frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent", "vision"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--mode", choices=("Raw", "Lit"), required=True)
    run(**vars(parser.parse_args()))
