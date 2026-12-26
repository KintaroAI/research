"""Task 00466. Independently check the paired clips, vision tuning and held readout."""
import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from cursor_check import array, require
import eight
import eight_verify as check
from manyblocks_verify import check_noise
import mazecursor
import mazecursor_verify as maze
import pairedvision_verify as prior
import passdepth_verify
from ratecontrol_check import exact


BASELINE = "02b7d1a5185b5aace38f4186b9817bbedd951670a692eebd117d52d111b28c03"
HELD = "2bef139abcae68f799cc8fea8c9eb0782b196b76c98e03475598638cf1f9c539"
EVENTS, STEPS, BATCH = 500000, 20000, 48
TICKS = np.array([1, 5, 6, 500, 5000, STEPS])


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def events(data, held):
    """Replay all physical actions and check the teacher by independent shortest distances."""
    n = len(data["actions"])
    before, after = (array(data[k], (n, 3), np.int64, k) for k in ("before", "after"))
    hit, explore = (array(data[k], (n,), bool, k) for k in ("hit", "explore"))
    commands = array(data["actions"], (n,), np.int8, "commands")
    exact(before[1:], after[:-1], "game continuity")
    maze.validate(before)
    result, clicked, wall = maze.step(before, commands)
    exact(hit, clicked, "successful clicks")
    exact(result[:, 0], after[:, 0], "cursor")
    exact(result[~hit], after[~hit], "non-reset boards")
    exact(before[:, 0] == before[:, 1], hit, "click at target")
    require(not (hit & explore).any(), "Exploration on target")
    starts = np.concatenate((before[:1], after[hit]))
    require(not np.isin(starts[:, 2], list(held)).any(), "Reserved maze used in tuning")
    require(all(6 <= int(mask).bit_count() <= 10 for mask in starts[:, 2]), "Wrong wall count")
    distances, lengths = maze.lengths(starts)
    ids = np.cumsum(hit)-hit
    optimal = maze.teacher(before, distances, ids)
    exact(commands[~explore], optimal[~explore], "teacher commands")
    blocked = (commands < 4) & (after[:, 0] == before[:, 0])
    return dict(mazes=len(starts), distinct_walls=len(np.unique(starts[:, 2])),
                shortest=[int(lengths.min()), int(lengths.max())], hits=int(hit.sum()),
                exploration=int(explore.sum()), changed_command=int((commands != optimal).sum()),
                blocked=int(blocked.sum()), wall=int(wall.sum()), miss=int(((commands == 4) & ~hit).sum()))


def draws(data, held):
    """Replay random decisions with the existing vm448 layout sampler, after checking dynamics."""
    rng = random.Random(46601)
    layouts = np.concatenate((data["before"][:1], data["after"][data["hit"]]))
    actions, hit = data["actions"], data["hit"]
    explore = np.zeros_like(hit)
    start = rng.randrange(36)
    offset = 0
    for layout, stop in zip(layouts, [*np.flatnonzero(hit), len(hit)], strict=True):
        expected, _ = mazecursor.layout(rng, start, rng.randint(8, 20), held)
        require(tuple(layout) == expected, "Different maze draw")
        for t in range(offset, stop):
            if rng.random() < .4:
                explore[t] = True
                require(actions[t] == rng.randrange(5), "Different random command")
        start, offset = expected[1], stop+1
    exact(explore, data["explore"], "random command positions")
    exact(data["lights"], check.lights(len(hit), 46602, 4), "training lamps")


def clips(data, index):
    """Build each frame directly from its event and parity without materializing the film."""
    frames = index[..., None]+np.arange(4)
    require(frames.min() >= 0 and frames.max() < 2*len(data["actions"]), "Incomplete input clip")
    row = frames.ravel()//2
    board = np.where(frames.reshape(-1, 1) % 2, data["after"][row], data["before"][row])
    pixels = maze.render(board, data["actions"][row], data["lights"][row])
    return pixels.reshape(*index.shape, 4, 64, 64)


def film_hash(data):
    """Hash every frame rebuilt directly from the states, commands and lights."""
    end = len(data["actions"])*2
    require(end % 4 == 0, "Expect a whole number of four-frame groups")
    h = hashlib.sha256()
    for i in range(0, end, 8192):
        h.update(clips(data, np.arange(i, min(i+8192, end), 4)))
    return h.hexdigest()


def schedule(plan):
    """Draw the same starts in decision units, then check frame parity separately."""
    rng = np.random.default_rng(46603)
    n = (STEPS, BATCH)
    idx = array(plan["index"], n, np.int64, "clip indices")
    exact(idx//2, rng.integers(EVENTS-2, size=n), "decision indices")
    phase = np.broadcast_to(np.repeat([0, 1], BATCH//2), n)
    exact(idx % 2, phase, "group phases")
    exact(plan["sigma"], rng.integers(26, size=n, dtype=np.uint8), "first noise scales")
    return idx[TICKS-1], plan["sigma"][TICKS-1]


def training(out, data, model):
    config = json.loads((out/"config.json").read_text())
    expected = dict(initial=check.VISION, setup="Noisy", seed=46601, plan=46603, noise=46604,
                    steps=STEPS, lr=1e-4, batch=BATCH, moves=EVENTS, video=film_hash(data))
    require(all(config[k] == v for k, v in expected.items()), "Different settings or film")
    index, sigma = schedule(check.load(out/"plan.npz"))
    audit = check.load(out/"audit.npz")
    exact(audit["ticks"], TICKS, "audit clocks")
    clean = clips(data, index)
    exact(audit["target"], clean, "clean training targets")
    inputs = array(audit["inputs"], clean.shape, np.uint8, "noisy inputs")
    shape = (-1, 4, 64, 64)
    check_noise(inputs.reshape(shape), clean.reshape(shape), sigma.ravel())
    terms = np.load(out/"terms.npy", allow_pickle=False)
    array(terms, (STEPS, 2), np.float32, "costs")
    require(np.isfinite(terms).all() and (terms >= 0).all(), "Invalid costs")
    # Only first-pass inputs are archived. Full two-pass replay runs on the training device.
    first, = passdepth_verify.replay_terms(model, inputs[0], clean[0], 1)
    np.testing.assert_allclose(first, terms[0, 0], rtol=0, atol=1e-6)
    print("Verified", EVENTS*2, "frames,", STEPS*BATCH, "clip starts,", index.size,
          "sampled targets and noise scales. First CPU cost difference", abs(first-terms[0, 0]))


def optimizer(state, model):
    group, = state["param_groups"]
    params = group["params"]
    require(group["lr"] == 1e-4 and group["betas"] == (.9, .999) and group["weight_decay"] == 0
            and len(set(params)) == len(params) and set(params) == set(state["state"]),
            "Changed optimizer settings")
    for key, p in zip(params, model.parameters(), strict=True):
        item = state["state"][key]
        require(item["step"].item() == STEPS, "Expected fresh AdamW")
        for moment in ("exp_avg", "exp_avg_sq"):
            v = item[moment]
            require(v.shape == p.shape and v.dtype == p.dtype and torch.isfinite(v).all(),
                    "Invalid AdamW moment")
        require((item["exp_avg_sq"] >= 0).all(), "Negative second moment")


def adapted(out, model):
    path = out/"vision_20000.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.pop("state")
    require(checkpoint == dict(arm="Paired", tick=STEPS, source=check.VISION, model=model.cfg),
            "Unexpected adapted model metadata")
    require(all(v.isfinite().all() for v in state.values()), "Nonfinite visual parameters")
    require(any(not torch.equal(v, state[k]) for k, v in model.state_dict().items()), "Unchanged model")
    model.load_state_dict(state, strict=True)
    optimizer(torch.load(out/"optimizer_20000.pt", map_location="cpu", weights_only=True), model)
    return digest(path)


def evaluate(out, baseline, model, vision_hash):
    require(digest(baseline/"vision.npz") == BASELINE, "Different vm450 cases")
    starts, history, lamps = prior.reference()
    raw, tail, _ = prior.outcomes(starts, lamps)
    with np.load(baseline/"vision.npz", allow_pickle=False) as frozen:
        z = check.load(out/"vision.npz")
        for key, value in dict(starts=starts, history=history, raw=raw, tail=tail).items():
            exact(z[key], value, key)
            exact(z[key], frozen[key], "vm450 "+key)
    counts, commands, boards = prior.readings(history, z["history_read"])
    reset = check.read(history[:, ::2]).argmax(-1) == 4
    correct = (commands & boards).reshape(prior.N, 12, 2).all(-1)
    delta = prior.cpu(model, history, slice(None), z["history_read"])
    print("History", counts, "successful reset pairs", int(correct[reset].sum()), "of",
          int(reset.sum()), "max sampled CPU difference", delta, prior.issues(history, z["history_read"]))
    stats = dict(history=counts, vision=vision_hash)
    for key in ("aligned", "shifted"):
        frames, keep = prior.aligned_input(history, raw, tail, key == "shifted")
        stats[key] = prior.readings(raw, z[key])[0]
        delta = prior.cpu(model, frames, keep, z[key])
        print(key, stats[key], "max sampled CPU difference", delta, prior.issues(raw, z[key]))
    stats["pass"] = prior.passed(stats, prior.N)
    require(stats == json.loads((out/"summary.json").read_text()), "Incorrect reconstruction scores")
    print("Checked vm450 paired readout. Reached 99% at each alignment", stats["pass"])


def verify(out, baseline, vision):
    model, _ = eight.initial(vision, "cpu")
    _, held = mazecursor.held_layouts()
    require(check.digest(np.array(sorted(held), np.int64)) == HELD, "Different 899 reserved layouts")
    data = check.load(out/"stream.npz")
    require(len(data["actions"]) == EVENTS, "Incomplete stream")
    print("Verified real outcomes, held exclusions and routes", events(data, held), flush=True)
    draws(data, held)
    training(out, data, model)
    evaluate(out, baseline, model, adapted(out, model))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "baseline", "vision"):
        parser.add_argument("--"+name, type=Path, required=True)
    verify(**vars(parser.parse_args()))
