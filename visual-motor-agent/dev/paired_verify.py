"""Task 00467. Rebuild held interventions, dreams and actual play from the saved frames."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from cursor_check import array, require
import eight_verify as check
import mazecursor_verify as maze
import pairedvision_verify as prior
from pairedbase import initial
from ratecontrol_check import exact


TICKS = (0, 25000, 50000, 100000, 250000, 500000)
VISION = "cd2fddedf0d075fe15c4a32ecaf30372d21817398f62ea8c8ef524b8605bae98"


def choose(pixels):
    """Read all five lights, resolving equal sums in UDLRC order."""
    return check.read(pixels).argmax(-1).astype(np.int8)


def read(pixels):
    return maze.decode(pixels.reshape(-1, 1, 64, 64)).reshape(*pixels.shape[:-2], 3)


def probes(folder):
    data = check.load(folder/"probes.npz")
    starts, history, lights = prior.reference()
    for key, expected in dict(starts=starts, history=history, lights=lights).items():
        exact(data[key], expected, "vm450 "+key)
    d, lengths = maze.lengths(starts)
    state = starts
    ids = np.arange(len(starts))
    for t in range(8):
        a = maze.teacher(state, d, ids)
        state, hit, _ = maze.step(state, a)
        require(not hit.any(), "Premature scene change")
        exact(data["teacher"][:, t], a, "canonical teacher")
        exact(data["future"][:, t], state, "teacher outcomes")
    exact(read(history[:, -1]), starts, "visible starting boards")
    return data, d, lengths


def layout(rows, n):
    for key, tail in dict(policy=(8,), inserted=(5, 8), dream=(4,), free=(4,),
                          free_policy=(4,), live=(32,), live_policy=(32,)).items():
        array(rows[key], (n, *tail, 64, 64), np.uint8, key)
    array(rows["actions"], (n, 32), np.int8, "actions")
    array(rows["after"], (n, 32, 3), np.int64, "live boards")
    array(rows["hit"], (n,), np.int16, "click times")


def openings(data, rows, d):
    """Run each intervention in the simulator, including the policy and both controls."""
    start = data["starts"]
    n = len(start)
    ids = np.arange(n)
    teacher = data["teacher"][:, 0]
    command_image, fixed = (read(rows["policy"][:, k]) for k in range(2))
    own = choose(rows["policy"][:, 0])
    exact(rows["dream"][:, 0], rows["inserted"][ids, teacher, 0], "supplied first dream")
    for key in ("live", "free"):
        exact(rows[key+"_policy"][:, 0], rows["policy"][:, 0], key+" first proposal")
        exact(rows[key][:, 0], rows["inserted"][ids, own, 0], key+" first result")
    truth = []
    for a in range(5):
        board, hit, _ = maze.step(start, np.full(n, a))
        require(not hit.any(), "Unexpected successful intervention click")
        truth.append(board)
    truth = np.stack(truth, axis=1)
    expected = np.broadcast_to(np.arange(5), (n, 5))
    moved = truth[:, :, 0] != start[:, :1]
    blocked = ~moved & (expected < 4)
    supplied = expected == teacher[:, None]
    dims = read(rows["inserted"][:, :, 0]) == truth
    correct = dims.all(-1)
    lamp = choose(rows["inserted"][:, :, 0]) == expected
    fixed_ok = (fixed[:, None] == truth).all(-1)
    copy_ok = (start[:, None] == truth).all(-1)
    columns = dict(cursor=dims[..., 0], goal=dims[..., 1], walls=dims[..., 2],
                   exact=correct, command=lamp, joint=lamp & correct, fixed=fixed_ok, copy=copy_ok)
    masks = dict(all=np.ones_like(moved), changed=moved, blocked=blocked, misses=expected == 4,
                 teacher=supplied, other=~supplied, own=expected == own[:, None])
    masks.update({letter: expected == a for a, letter in enumerate("UDLRC")})
    groups = {}
    for name, mask in masks.items():
        groups[name] = {k: int(flags[mask].sum()) for k, flags in columns.items()}
        groups[name]["count"] = int(mask.sum())
    old = (command_image == start).all(-1)
    progress = d[ids, truth[ids, own, 0]] < d[ids, start[:, 0]]
    policy = dict(teacher=int((own == teacher).sum()), optimal=int(progress.sum()),
                  changed=int(moved[ids, own].sum()), blocked=int(blocked[ids, own].sum()),
                  misses=int((own == 4).sum()), exact=int(old.sum()), joint=int(old[own == teacher].sum()))
    return dict(policy=policy, inserted=groups, all_five=int(correct.all(1).sum()),
                command_five=int(lamp.all(1).sum()), joint_five=int((correct & lamp).all(1).sum()))


def path(start, teacher, d, commands, predictions):
    """Follow what was actually proposed, even after leaving the shortest route."""
    state = start
    ids = np.arange(len(start))
    actual = np.empty((*commands.shape, 3), np.int64)
    decreases = np.empty_like(commands, bool)
    for k, move in enumerate(commands.T):
        nxt, hit, _ = maze.step(state, move)
        require(not hit.any(), "Dream unexpectedly reached a reset")
        actual[:, k] = nxt
        decreases[:, k] = d[ids, nxt[:, 0]] < d[ids, state[:, 0]]
        state = nxt
    board = (read(predictions) == actual).all(-1)
    lamp = choose(predictions) == commands
    result = {}
    for label, flags in dict(teacher=commands == teacher, optimal=decreases, exact=board,
                             command=lamp, joint=board & lamp).items():
        result[label] = flags.sum(0).tolist()
        result[label+"_prefix"] = [int(flags[:, :k+1].all(1).sum()) for k in range(flags.shape[1])]
    return result


def live(data, rows, d, lengths, sample=None):
    """Rebuild both inputs per decision from observed states, never from guessed outcomes."""
    start = data["starts"]
    n, steps = rows["actions"].shape
    film = np.empty((n, 24+2*steps, 64, 64), np.uint8)
    film[:, :24] = data["history"]
    inputs = hashlib.sha256()
    actions = np.full((n, steps), -1, np.int8)
    after = np.full((n, steps, 3), -1, np.int64)
    hit = np.zeros(n, np.int16)
    optimal = np.zeros((n, steps), bool)
    moved = np.zeros_like(optimal)
    scored = np.zeros_like(optimal)
    state = start.copy()
    for t in range(steps):
        ids = np.flatnonzero(hit == 0)
        if not len(ids):
            break
        before = state[ids]
        a = actions[ids, t] = choose(rows["live_policy"][ids, t])
        result, clicks, _ = maze.step(before, a)
        state[ids] = after[ids, t] = result
        hit[ids[clicks]] = t+1
        scored[ids, t] = ~clicks
        moved[ids, t] = before[:, 0] != result[:, 0]
        optimal[ids, t] = clicks | (d[ids, result[:, 0]] < d[ids, before[:, 0]])
        for k, (board, key) in enumerate(((before, "live_policy"), (result, "live"))):
            j = 2*t+k
            history = np.ascontiguousarray(film[ids, j:j+24])
            inputs.update(history)
            if sample is not None and t:
                i = t % len(ids)
                sample(history[i:i+1], rows[key][ids[i:i+1], t:t+1])
            film[ids, j+24] = maze.render(board, a, data["lights"][ids, t])
    require(rows["history_sha256"].item() == inputs.hexdigest(), "Different live inputs")
    exact(rows["actions"], actions, "live commands or padding")
    exact(rows["after"], after, "simulator outputs or padding")
    exact(rows["hit"], hit, "completion times")
    inactive = actions < 0
    require(not rows["live"][inactive].any() and not rows["live_policy"][inactive].any(),
            "Forecast after terminal click")
    correct = (read(rows["live"][scored]) == after[scored]).all(-1)
    lamp = choose(rows["live"][scored]) == actions[scored]
    stalled = scored & ~moved
    misses = stalled & (actions == 4)
    blocked = stalled & ~misses
    complete = hit > 0
    surplus = hit[complete]-1-lengths[complete]
    return dict(clicks=int(complete.sum()), reached=int((after[..., 0] == start[:, 1:2]).any(1).sum()),
                shortest=int((surplus == 0).sum()), excess=int(surplus.sum()),
                eight=int(optimal[:, :8].all(1).sum()), decisions=int((~inactive).sum()),
                blocked=int(blocked.sum()), misses=int(misses.sum()), stalls=int(stalled.sum()),
                stalled=int(stalled.any(1).sum()), optimal=int(optimal.sum()), scored=int(scored.sum()),
                exact=int(correct.sum()), changed=int(moved.sum()), changed_exact=int(correct[moved[scored]].sum()),
                blocked_exact=int(correct[blocked[scored]].sum()), command=int(lamp.sum()),
                joint=int((lamp & correct).sum()))


def scores(data, d, lengths, rows, tick, sample=None):
    n = len(data["starts"])
    layout(rows, n)
    teacher = data["teacher"][:, :4]
    prediction = rows["policy"]
    paths = {}
    for key, moves, boards in (("dream", teacher, rows["dream"]),
                               ("free", choose(rows["free_policy"]), rows["free"]),
                               ("prior", choose(prediction[:, ::2]), prediction[:, 1::2])):
        paths[key] = path(data["starts"], teacher, d, moves, boards)
    return dict(games=n, tick=tick, **openings(data, rows, d), **paths,
                play=live(data, rows, d, lengths, sample))


def imagination(data, rows, ids, sample):
    """Replay the five interventions and dreams. Keep raw lower rows without tile snapping."""
    past = data["history"][ids]
    starts = data["starts"][ids]
    lights = data["lights"][ids]
    sample(past, rows["policy"][ids])
    for a in range(5):
        image = maze.render(starts, np.full(len(ids), a), lights[:, 0])
        given = np.concatenate((past[:, 1:], image[:, None]), axis=1)
        sample(given, rows["inserted"][ids, a])
    for key in ("dream", "free"):
        movie = np.empty((len(ids), 32, 64, 64), np.uint8)
        movie[:, :24] = past
        for j in range(4):
            t = 2*j
            if key == "dream":
                command = data["teacher"][ids, j]
            else:
                forecast = rows["free_policy"][ids, j:j+1]
                command = choose(forecast[:, 0])
                if j:
                    sample(movie[:, t:t+24], forecast)
            strip = maze.render(starts, command, lights[:, j])[:, :16]
            movie[:, t+24:t+26, :16] = strip[:, None]
            movie[:, t+24, 16:] = movie[:, t+23, 16:]
            predicted = rows[key][ids, j:j+1]
            if j:
                sample(movie[:, t+1:t+25], predicted)
            movie[:, t+25, 16:] = predicted[:, 0, 16:]


def cpu(codec, model, weights, samples):
    checked, maximum = 0, 0
    for length in (8, 1):
        selected = [(x, y) for x, y in samples if y.shape[1] == length]
        inputs, targets = (np.concatenate(parts) for parts in zip(*selected, strict=True))
        for offset in range(0, len(inputs), 16):
            batch = slice(offset, offset+16)
            predicted, _ = check.predict(codec, model, weights, inputs[batch])
            error = check.close_pixels(predicted[:, :length], targets[batch], "paired moves")
            maximum = max(maximum, error)
        checked += len(inputs)
    return checked, maximum


@torch.inference_mode()
def verify(out, vision, tick=None):
    with (vision/"vision_20000.pt").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == VISION, "Expected vm451")
    codec, model = initial(vision, "cpu")
    require(all(not m.training and not any(p.requires_grad for p in m.parameters())
                for m in (codec, model)), "Expected frozen evaluation")
    folder = out/"eval"
    data, d, lengths = probes(folder)
    for t in TICKS if tick is None else (tick,):
        path = folder/str(t)
        rows = check.load(path/"predictions.npz")
        weights = np.load(out/"demo/weights"/f"{t}.npy", allow_pickle=False)
        array(weights, (check.WIDTH,), np.float32, "predictor weights")
        sha = check.digest(weights)
        require(np.isfinite(weights).all() and rows["weights_sha256"].item() == sha
                and (t != 0 or sha == check.INITIAL), "Different evaluation checkpoint")
        samples = []

        def sample(x, y):
            samples.append((x.copy(), y.copy()))

        summary = scores(data, d, lengths, rows, t, sample)
        require(summary == json.loads((path/"summary.json").read_text()), "Different evaluation scores")
        # Sample two starts from each of the three distance bands.
        imagination(data, rows, np.arange(0, prior.N, 48), sample)
        count, maximum = cpu(codec, model, weights, samples)
        print(t, "verified all five", summary["all_five"], "clicks", summary["play"]["clicks"],
              "CPU forecasts", count, "largest pixel difference", maximum, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "vision"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--tick", type=int, choices=TICKS)
    verify(**vars(parser.parse_args()))
