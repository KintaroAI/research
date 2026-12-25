"""Task 00459. Check real action transitions, supervision and readouts independently."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import boardvision_verify as vision_check
import cursor_check
from cursor_check import array, require
from folio_eval import archive
import manyblocks_verify as boards
from movingboard_train import digest, selection
import passdepth_verify
from ratecontrol_check import exact
import shared_vision
import square_check
from twopass_eval import load_checkpoint


STEPS = (1, 2, 5, 10, 50, 100, 1000)
TICKS = np.array([1, 500, 24000, 24001, 40000])


def check_walk(states, actions, counts):
    """Check all five poses with the pre-action cell independent of frame rendering."""
    n = len(states)
    array(states, (n, 5, 12), np.int16, "states")
    array(actions, (n, 4), np.int8, "actions")
    array(counts, (n,), np.uint8, "counts")
    require((counts <= 10).all() and (actions >= 0).all() and (actions <= 4).all(), "Bad actions/counts")
    c, g, blocks = states[:, :, 0], states[:, :, 1], states[:, :, 2:]
    used = np.arange(10) < counts[:, None, None]
    require(((c >= 0) & (c < 36) & (g >= 0) & (g < 36)).all(), "Invalid cursor or goal")
    require(np.all(np.where(used, (blocks >= 0) & (blocks < 36), blocks == -1)), "Bad obstacle padding")
    require(not ((blocks == c[:, :, None]) | (blocks == g[:, :, None])).any(), "Blocked object")
    ordered = np.sort(blocks, axis=-1)
    require(not ((np.diff(ordered, axis=-1) == 0) & (ordered[:, :, 1:] >= 0)).any(), "Repeated block")
    dy, dx = np.diff(c//6, axis=1), np.diff(c % 6, axis=1)
    exact(dy, np.array([-1, 1, 0, 0, 0], np.int16)[actions], "row transition")
    exact(dx, np.array([0, 0, -1, 1, 0], np.int16)[actions], "column transition")
    click = actions == 4
    exact(click, c[:, :-1] == g[:, :-1], "required click")
    exact(click, np.diff(g, axis=1) != 0, "goal refresh")
    exact(click & (counts[:, None] > 0), (np.diff(ordered, axis=1) != 0).any(2), "obstacle refresh")
    require((~click[:, 1:]).any(1).all(), "Static visible clip")


def held_pairs():
    held = cursor_check.trials()[0][:180, :2]
    mask = np.eye(36, dtype=bool)
    mask[np.arange(36) % 3 != 0] = False
    mask[held[:, 0], held[:, 1]] = True
    require(mask.sum() == 192, "Incorrect held pairs")
    return mask


def render(states, commands, lights):
    """Draw the commanded post-move frame without using the training renderer."""
    positions = states[:, 1:]
    images = square_check.render()[positions[..., 0], positions[..., 1]]
    for i, t in np.ndindex(commands.shape):
        for cell in positions[i, t, 2:]:
            if cell < 0:
                break
            y, x = divmod(int(cell), 6)
            images[i, t, 17+8*y:24+8*y, 9+8*x:16+8*x] = 122
        if commands[i, t] >= 0:
            x = 8+10*int(commands[i, t])
            images[i, t, 4:12, x:x+8] = lights[i, t]
    return images


def samples(out):
    with np.load(out/"samples.npz", allow_pickle=False) as f:
        data = dict(f)
    states, a, counts = (data[k] for k in ("starts", "actions", "counts"))
    check_walk(states, a, counts)
    exact(counts, np.repeat(np.arange(11, dtype=np.uint8), 72), "probe counts")
    for i in range(11):
        exact(states[72*i:72*i+72, :, :i+2], states[-72:, :, :i+2], "nested positions")
        exact(a[72*i:72*i+72], a[-72:], "actions across counts")
    held = held_pairs()[states[..., 0], states[..., 1]]
    require(held[:, 1].all(), "First visible pair must be held")
    lights = np.tile(boards.patterns(72, 45905), (11, 1, 1, 1))
    rng = np.random.default_rng(45906)
    noise = np.tile(25*rng.standard_normal((72, 4, 64, 64), dtype=np.float32), (11, 1, 1, 1))
    for name, actions in (("Off", np.full_like(a, -1)), ("Speckled", a)):
        truth = render(states, actions, lights)
        exact(data[name+"_0"], truth, "clean test clips")
        exact(data[name+"_25"], np.rint(truth+noise).clip(0, 255).astype(np.uint8), "noisy test clips")
    print("Held test positions by visible frame", held[:, 1:].sum(0),
          "clips with visible target refresh", int((a[:, 1:] == 4).any(1).sum()))
    return data


def schedule(out):
    with np.load(out/"schedule.npz", allow_pickle=False) as f:
        p = dict(f)
    held = held_pairs()
    array(p["starts"], (40000, 48, 5, 12), np.int16, "all training states")
    rng = np.random.default_rng(45901)
    for key, limit, dtype in (("counts", 11, np.uint8), ("sigma", 26, np.uint8), ("lights", 32768, np.int32)):
        exact(p[key], rng.integers(limit, size=(40000, 48), dtype=dtype), "random draws "+key)
    for i in range(0, 40000, 500):
        sl = slice(i, i+500)
        states = p["starts"][sl].reshape(-1, 5, 12)
        actions = p["actions"][sl].reshape(-1, 4)
        counts = p["counts"][sl].ravel()
        check_walk(states, actions, counts)
        require(not held[states[:, :, 0], states[:, :, 1]].any(), "Held pair in training")
        g, b = (states[counts == 1, :, j] for j in (1, 2))
        require(not ((b == (g ^ 1)) | (b == 6*((g//6) ^ 1)+g % 6)).any(), "Reserved obstacle")
    print("Checked all", p["counts"].size, "training clips including hidden states, transitions and held pairs.")
    return {k: v[TICKS-1] for k, v in p.items()}


def training(out, static, vision, plan):
    info = json.loads((out/"selection.json").read_text())
    require(info == selection(static), "Static model selection differs")
    folder = out/"Moving"
    record = json.loads((folder/"training.json").read_text())
    arm = info["winner"]
    require(record["setup"] == arm and record["initial"] == shared_vision.SHA256 and
            record["schedule"] == digest(out/"schedule.npz") and record["first_noise_seed"] == 45903 and
            record["batch"] == 48 and record["steps"] == list(boards.TICKS), "Training configuration")
    with np.load(folder/"audit.npz", allow_pickle=False) as f:
        exact(f["ticks"], TICKS, "training sample ticks")
        inputs, clean = f["inputs"], f["target"]
    actions = plan["actions"].copy()
    actions[:, :24] = -1
    lights = boards.patterns(32768, 45902)[plan["lights"]]
    expected = render(plan["starts"].reshape(-1, 5, 12), actions.reshape(-1, 4), lights.reshape(-1, 4, 8, 8))
    exact(clean, expected.reshape(clean.shape), "CPU rendered training targets")
    boards.check_noise(inputs.reshape(expected.shape), expected, plan["sigma"].ravel())
    model = shared_vision.load("cpu", folder=vision)
    noise = passdepth_verify.noisy_audit(folder, TICKS) if arm == "Noisy" else None
    terms = np.load(folder/"terms.npy", allow_pickle=False)
    depth = passdepth_verify.DEPTH[arm]
    array(terms, (40000, depth), np.float32, "pass losses")
    require(np.isfinite(terms).all() and (terms >= 0).all(), "Invalid terms")
    np.testing.assert_allclose(np.load(folder/"losses.npy", allow_pickle=False),
                               terms.mean(1, dtype=np.float64), rtol=5e-7, atol=0)
    estimates = passdepth_verify.replay_terms(model, inputs[0], clean[0], depth, noise)
    np.testing.assert_allclose(estimates[:2], terms[0, :2], rtol=0, atol=.0002)
    for tick in boards.TICKS:
        vision_check.weights(folder, "Moving", tick, model)
    boards.check_optimizer(folder, model)
    print("Checked 240 rendered training clips, loss means, checkpoints and Adam. First CPU loss differences",
          np.abs(terms[0]-estimates))
    return model, load_checkpoint(static/arm, arm, 40000, "cpu")


def inspect_frames(images, states, actions, lit):
    """Independent signed template gains and integer per-frame light decisions."""
    kind = boards.classify(vision_check.cells(images))
    present = states[:, 1:, :, None] == np.arange(36)
    tie = (kind == 5).any(axis=2)
    obj = (((kind == 1) | (kind == 3)), ((kind == 2) | (kind == 3)), kind == 4)
    expected = (present[:, :, 0], present[:, :, 1], present[:, :, 2:].any(2))
    cursor, goal, block = [(x == y).all(-1) & ~tie for x, y in zip(obj, expected, strict=True)]
    panel = images[:, :, 4:12, 8:58].reshape(len(images), 4, 8, 5, 10)
    levels = panel[..., :8].sum((2, 4), dtype=np.int32)
    rank = np.sort(levels, axis=-1)
    tied = rank[:, :, -1] == rank[:, :, -2]
    winner = np.take_along_axis(levels, actions[:, :, None], -1)[:, :, 0] == rank[:, :, -1]
    return dict(cursor=cursor, goal=goal, block=block, exact=cursor & goal & block, tied=tie,
                winner=(~tied & winner & lit), command_tie=tied & lit, bright=rank[:, :, -1]*8 >= 915*64)


@torch.inference_mode()
def feedback(out, arm, model, data, display, sigma, row):
    name = f"{display}_{sigma}"
    lit = display == "Speckled"
    with np.load(out/arm/f"trace_{name}.npz", allow_pickle=False) as f:
        t = dict(f)
    identity = t["winner"] if lit else ~t["bright"]
    strict = identity & t["bright"] if lit else identity
    joint = strict & t["exact"]
    masks = dict(board=t["exact"], strict_command=strict, command=identity, joint=joint)
    previous = data[name]
    ids = np.array([i*72+j for i in range(11) for j in (1, 60)])
    for step in STEPS:
        i = step-1
        item = row[str(step)]
        with np.load(out/arm/"frames"/f"{name}_{step}.npz", allow_pickle=False) as f:
            raw = f["frames"]
        for k, value in inspect_frames(raw, data["starts"], data["actions"], lit).items():
            exact(t[k][i], value, "saved frame classification "+k)
        for k, m in masks.items():
            h = item["history"][k]
            require(h["endpoint"] == int(m[i].all(1).sum()) and
                    h["uninterrupted"] == int(m[:step].all((0, 2)).sum()), "History mismatch "+k)
        for j in range(4):
            require(item["by_position"][str(j+1)]["joint_frames"] == int(joint[i, :, j].sum()),
                    "Wrong temporal slot")
        if step <= 2:
            code = model.codes(torch.from_numpy(previous[ids]))
            require(code.shape == (22, 1, 64, 4, 4), "Latent shape changed")
            predicted = (model.paint(code)*255).round().clamp(0, 255).numpy()
            require(np.abs(predicted-raw[ids]).max() <= 1, "CPU replay differs")
            previous = raw
    return {k: v.all(2) for k, v in masks.items()}


def paired(static, moving):
    return dict(both=int((static & moving).sum()), moving_only=int((moving & ~static).sum()),
                static_only=int((static & ~moving).sum()), neither=int((~static & ~moving).sum()))


def compare_pair(old, new, actions):
    """Matched first, last and uninterrupted scores. Split out in-clip clicks."""
    click = (actions[:, 1:] == 4).any(1)
    groups = dict(all=np.ones(len(click), dtype=bool), refresh=click, no_refresh=~click)
    comparisons = {}
    for k in old:
        first, end = paired(old[k][0], new[k][0]), paired(old[k][-1], new[k][-1])
        uninterrupted = paired(old[k].all(0), new[k].all(0))
        comparisons[k] = dict(first=first, final=end, uninterrupted=uninterrupted)
    breakdown = {g: paired(old["joint"][0, take], new["joint"][0, take]) for g, take in groups.items()}
    return dict(paired=comparisons, first_joint_by_refresh=breakdown)


def verify(out, static, vision):
    data = samples(out)
    moving, reference = training(out, static, vision, schedule(out))
    models = {"Static": reference, "Moving": moving}
    scores = {a: json.loads((out/a/"summary.json").read_text())["arms"] for a in models}
    comparisons = {}
    for display in ("Speckled", "Off"):
        for s in ("0", "25"):
            results = [feedback(out, a, m, data, display, s, scores[a][display][s]) for a, m in models.items()]
            name = f"{display}_{s}"
            comparisons[name] = compare_pair(*results, data["actions"])
            print(name, "joint, first / last / uninterrupted", comparisons[name]["paired"]["joint"])
    archive(out/"paired.json", comparisons, False)
    print("Verified 56 saved reconstructions per clip and 352 one-step CPU replays.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "static", "vision"):
        parser.add_argument("--"+key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
