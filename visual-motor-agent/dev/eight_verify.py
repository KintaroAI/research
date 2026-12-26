"""Task 00460. Audit forecast timing, real post-action feedback and frozen tests on CPU."""
import argparse
from functools import cache
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from boardvision_verify import cells
import cursor_check as cursor
from cursor_check import array, require
import cursorblock_check as obstacles
from manyblocks_verify import classify
from ratecontrol_check import exact
import square_check
from twopass_eval import load_checkpoint
import latent_wm


VISION = "5db57aa4c731c8bf7db6a93585030034440410de81ac121895edc0942be2014e"
INITIAL = "734f19325d402c2a6bc1d1a17ceca28f94b48b0d74c0251db88611cf6acc4efa"
CODES = np.frombuffer(b"UDLRC", "S1")
WIDTH = 2699200


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def lights(count, seed, stride=1):
    rng = np.random.default_rng(seed)
    pixels = np.full((count, 64), 48, np.uint8)
    for row in pixels:
        row[rng.permutation(64)[:48]] = 225
        for _ in range(stride-1):
            rng.permutation(64)
    return pixels.reshape(count, 8, 8)


def read(frames):
    """Sum each individual 8x8 patch without mixing command times."""
    return np.stack([frames[..., 4:12, x:x+8].sum(axis=(-1, -2), dtype=np.int32)
                     for x in range(8, 49, 10)], axis=-1)


@cache
def pictures():
    images = square_check.render()
    images.setflags(write=False)
    return images


def feedback(states, commands=None, patterns=None):
    """Produce actual post-command frames independently of the game renderer."""
    images = obstacles.render(pictures(), states.astype(np.int16))
    if commands is not None:
        require(((commands >= 0) & (commands <= 4)).all(), "Invalid executed command")
        for k in range(5):
            x = 8+10*k
            images[commands == k, 4:12, x:x+8] = patterns[commands == k]
    return images


def step(states, commands):
    """Replay a batch through the command, before any target replacement."""
    c, g, b = states.astype(np.int16).T
    move = cursor.move(c, CODES[commands])
    after = states.copy()
    after[:, 0] = np.where(move == b, c, move)
    return after, (c == g) & (commands == 4)


def starts():
    layouts = cursor.trials()[0][:180].copy()
    c, g = layouts[:, :2].T
    layouts[:, 2] = np.where(c//6 != g//6, g ^ 1, (g//6 ^ 1)*6 + g % 6)
    return np.vstack([layouts, obstacles.trials()[72:216]])


def positions(frames):
    """Read all 36 cells by integer template gains over background."""
    kind = classify(cells(frames))
    masks = np.stack([kind % 2 == 1, (kind == 2) | (kind == 3), kind == 4], axis=2)
    count = masks.sum(-1)
    found = np.where(count == 0, -1, np.where(count > 1, -2, masks.argmax(-1)))
    return np.where((kind == 5).any(-1)[..., None], -3, found).astype(np.int16)


def transitions(data, demo=False):
    """Check movement, clicks and the exact twelve-miss timeout on a single stream."""
    n = len(data["actions"])
    a = array(data["actions"], (n,), np.int8, "choices")
    require(((a >= 0) & (a <= 4)).all(), "Unknown command")
    before, after = (array(data[k], (n, 3), np.uint8, k) for k in ("before", "after"))
    exact(before[1:], after[:-1], "state continuity")
    c, g, b = np.vstack((before, after[-1:])).astype(int).T
    require(max(c.max(), g.max(), b.max()) < 36 and ((b != c) & (b != g)).all(),
            "Object outside board or behind obstacle")
    require(((b != (g ^ 1)) & (b != ((g//6 ^ 1)*6 + g % 6))).all(), "Reserved obstacle")
    expected, hit = step(before, a)
    exact(hit, data["hit"], "successful click")
    exact(expected[:, 0], after[:, 0], "cursor path")
    timeout = np.zeros(n, bool)
    if demo:
        correct = cursor.teacher(*before[:, :2].astype(int).T)
        exact(CODES[a], correct, "teacher route")
        held = cursor.trials()[0][:180, :2]
        require(not np.isin(c*36+g, held[:, 0]*36+held[:, 1]).any(), "Held training pair")
        require(np.all(hit | (before[:, 0] != after[:, 0])), "Blocked demonstration")
    else:
        misses = 0
        for t, good in enumerate(hit):
            misses = 0 if good else misses+1
            if misses == 12:
                timeout[t] = True
                misses = 0
    exact(timeout, data["timeout"], "timeout")
    changed = hit | timeout
    exact(before[~changed, 1:], after[~changed, 1:], "non-refresh scenery")
    require((after[changed, 0] != after[changed, 1]).all()
            and (after[changed, 2] != before[changed, 2]).all(), "Refresh on cursor or repeated block")


def history(data, observed, length):
    """Last length images after observed decisions. Zero and earlier use the blank initial board."""
    require(0 <= observed <= len(data["actions"]), "Outside stream")
    rows = slice(max(0, observed-length), observed)
    real = feedback(data["after"][rows], data["actions"][rows], data["lights"][rows])
    pad = np.repeat(feedback(data["before"][:1]), length-len(real), axis=0)
    return np.concatenate((pad, real))


def audit_windows(folder, data, play):
    with np.load(folder/"audit.npz", allow_pickle=False) as f:
        ticks, batch = f["ticks"], f["windows"]
        array(batch, (len(ticks), 32, 64, 64), np.uint8, "training windows")
        require(ticks[0] == 8 and ticks[-1] == len(data["actions"])
                and (np.diff(ticks.astype(int)) > 0).all(), "Missing boundary windows")
        if play:
            hands = array(f["hands"], (len(ticks), 24, 64, 64), np.uint8, "input histories")
        for i, t in enumerate(ticks.astype(int)):
            exact(batch[i], history(data, t, 32), f"matured window at {t}")
            if play:
                exact(hands[i], history(data, t-1, 24), f"unseen future at {t}")
    if play:
        first = np.load(folder/"first.npy", allow_pickle=False)
        exact(first, np.stack([history(data, i, 24) for i in range(8)]), "initial forecast histories")
        exact(first[0], batch[0, :24], "first history at maturity")
    return len(ticks)


SAVES = dict(demo=(0, 500, 3000, 6000, 12000, 25000, 50000, 100000),
             play=(500, 3000, 6000, 12000))


def weights(folder, tick):
    w = np.load(folder/f"weights/{tick}.npy", allow_pickle=False)
    require(np.isfinite(w).all(), "Nonfinite checkpoint")
    return array(w, (WIDTH,), np.float32, "checkpoint")


def snapshots(folder, phase):
    hashes = [digest(weights(folder, tick)) for tick in SAVES[phase]]
    require(len(set(hashes)) == len(hashes), "Repeated checkpoint")
    if phase == "demo":
        require(hashes[0] == INITIAL, "Different initialization")
    ticks = (0, 500, 100000) if phase == "demo" else (500, 12000)
    for tick in ticks:
        steps = (99993 if phase == "play" else 0) + max(0, tick-7)
        with np.load(folder/f"optimizer/{tick}.npz", allow_pickle=False) as opt:
            exact(opt["steps"], np.array(steps, np.int64), "matured update count")
            exact(opt["weights"], weights(folder, tick), "Adam checkpoint")
            for key in ("m", "v"):
                moment = array(opt[key], (WIDTH,), np.float32, key)
                require(np.isfinite(moment).all() and bool(moment.any()) == bool(steps),
                        "Invalid moments")
                if key == "v":
                    require((moment >= 0).all(), "Negative second moment")


@torch.inference_mode()
def predict(model, predictor, weights, frames):
    torch.nn.utils.vector_to_parameters(torch.from_numpy(weights), predictor.parameters())
    x = torch.from_numpy(np.ascontiguousarray(frames))
    past = model.codes(x[:, :24])
    y = past[:, -1:] + predictor.ahead_block(past)
    require(past.shape[1:] == (6, 64, 4, 4) and y.shape[1:] == (2, 64, 4, 4), "Invalid code counts")
    pixels = model.paint(y)
    loss = None
    if x.size(1) == 32:
        target = x[:, 24:]
        loss = [(model.codes(target)-y).square().mean().item(),
                (pixels-target.float()/255).square().mean().item()]
    require(torch.isfinite(pixels).all(), "Invalid CPU prediction")
    return (255*pixels).round().clip(0, 255).byte().numpy(), loss


def close_pixels(cpu, gpu, name):
    require(cpu.shape == gpu.shape and cpu.dtype == gpu.dtype == np.uint8, "Different shapes")
    delta = np.abs(cpu.astype(np.int16)-gpu)
    require(delta.max() <= 2 and delta.mean() < .05, "Different CPU forecast for "+name)
    return int(delta.max())


def replay(out, phase, data, model, predictor, forecasts):
    folder = out/phase
    losses = np.load(folder/"losses.npy", allow_pickle=False)
    array(losses, (len(data["actions"])-7, 2), np.float32, "matured losses")
    require(np.isfinite(losses).all() and (losses >= 0).all() and (losses[:, 1] <= 1).all(),
            "Invalid losses")
    errors, maxima = [], []
    initial = (out/"demo", 0 if phase == "demo" else 100000)
    for t in (0, *[t for t in SAVES[phase][:-1] if t]):
        w = weights(folder, t) if t else weights(*initial)
        # The first update uses the unchanged starting model after the eighth outcome.
        end = max(t+1, 8)
        window = history(data, end, 32)
        _, loss = predict(model, predictor, w, window[None])
        errors.append(abs(np.asarray(loss)-losses[end-8]))
        if forecasts is not None:
            sample = range(8) if t == 0 else [t]
            obs = np.stack([history(data, i, 24) for i in sample])
            cpu, _ = predict(model, predictor, w, obs)
            maxima.append(close_pixels(cpu, forecasts[list(sample)], f"live {t+1}"))
    delta = np.max(errors, axis=0)
    require((delta < .0002).all(), f"CPU loss differs by {delta}")
    print(phase, "CPU loss checks", len(errors), "max differences", delta,
          "live pixel maxima", maxima, flush=True)


def seeded(data, demo):
    """Regenerate every placement using a geometric path mask and independent split."""
    from cursorblock_verify import pools
    n = len(data["actions"])
    exact(data["lights"], lights(n, 46003 if demo else 46004, 4), "seeded command lights")
    rng = np.random.default_rng(46001 if demo else 46002)
    legal = cursor.trials()[1]
    goals = [legal[legal[:, 0] == i, 1] for i in range(36)]
    c = None
    goal, block = -1, -1
    for t in np.r_[-1, np.flatnonzero(data["hit"] | data["timeout"])]:
        if t >= 0:
            c = int(data["after"][t, 0])
        if demo:
            if t < 0:
                c, goal = legal[rng.integers(len(legal))].tolist()
            else:
                goal = int(rng.choice(goals[c]))
            blocks = [b for g, b in pools(c)[0] if g == goal and b != block]
            block = rng.choice(blocks)
        else:
            if t < 0:
                c = int(rng.integers(36))
            kind = rng.integers(2)
            for group in (kind, 1-kind):
                choices = [(g, b) for g, b in pools(c)[group] if b != block and g != goal]
                if choices:
                    break
            goal, block = choices[rng.integers(len(choices))]
        recorded = data["before"][0] if t < 0 else data["after"][t]
        require(tuple(recorded) == (c, goal, block), f"Wrong placement after {t+1}")


def check_stream(out, phase, model, predictor):
    folder = out/phase
    with np.load(folder/"stream.npz", allow_pickle=False) as f:
        data = dict(f)
    n = SAVES[phase][-1]
    demo = phase == "demo"
    expected = dict(phase=phase, n=n, start_age=0 if demo else 99993,
                    rate=3e-5 if demo else 3e-6, predictor=INITIAL, vision=VISION,
                    params=WIDTH, seed=23301, world=46001 if demo else 46002,
                    light=46003 if demo else 46004)
    info = json.loads((folder/"config.json").read_text())
    require(all(info[k] == v for k, v in expected.items()), "Wrong training settings")
    require(len(data["actions"]) == n, "Incomplete stream")
    transitions(data, phase == "demo")
    seeded(data, phase == "demo")
    snapshots(folder, phase)
    count = audit_windows(folder, data, phase == "play")
    forecasts = None
    if phase == "play":
        forecasts = np.load(folder/"forecasts.npy", mmap_mode="r", allow_pickle=False)
        array(forecasts, (n, 8, 64, 64), np.uint8, "issued forecasts")
        totals = read(forecasts[:, 0])
        exact(totals.argmax(-1).astype(np.int8), data["actions"], "executed first command")
        ties = (totals == totals.max(-1, keepdims=True)).sum(-1) > 1
        print("First-frame command ties", int(ties.sum()))
    replay(out, phase, data, model, predictor, forecasts)
    print(phase, n, "actions", n-7, "updates", count, "sample windows",
          int(data["hit"].sum()), "hits", int(data["timeout"].sum()), "timeouts", flush=True)
    return data


def practice(states, actions, patterns):
    """Independently check each teacher action, pre-click movement and rendered feedback."""
    n, length = actions.shape
    before, after = [s.reshape(-1, 3) for s in (states[:, :-1], states[:, 1:])]
    wanted = cursor.teacher(*before[:, :2].T)
    exact(CODES[actions.ravel()], wanted, "teacher actions")
    real, click = step(before, actions.ravel())
    exact(real[:, 0], after[:, 0], "teacher cursor")
    exact(real[~click], after[~click], "teacher scene")
    require((after[click, 1:] != before[click, 1:]).all(), "Failed to change scene")
    require((before[~click, 0] != after[~click, 0]).all(), "Impossible teacher route")
    return feedback(after, actions.ravel(), patterns.reshape(-1, 8, 8)).reshape(n, length, 64, 64)


def check_probes(d, model):
    first = starts()
    expected = np.vstack((first, first[:180]))
    exact(d["starts"], expected, "frozen layouts")
    exact(d["previous"][:, -1], expected[:180], "warm arrivals")
    require((d["prior_actions"][:, -1] == 4).all(), "Missing warm click")
    noise = lights(324*12, 46012, 4).reshape(324, 12, 8, 8)
    exact(d["lights"], np.vstack((noise, noise[:180])), "matched feedback")
    for key, n, seed in (("prior_lights", 24, 46013), ("target_lights", 8, 46014)):
        exact(d[key], lights(180*n, seed, 4).reshape(180, n, 8, 8), key)
    warm = practice(d["previous"], d["prior_actions"], d["prior_lights"])
    states = np.concatenate((first[:180, None], d["future"]), axis=1)
    target = practice(states, d["teacher"], d["target_lights"])
    exact(target, d["target"], "true future pixels")
    exact(positions(target), d["future"], "future objects")
    with torch.inference_mode():
        restored = model.paint(model.codes(torch.from_numpy(target[:12])))
        close_pixels((restored*255).round().byte().numpy(), d["ceiling"][:12], "reconstruction")
    return np.vstack((np.repeat(feedback(first)[:, None], 24, axis=1), warm))


GROUPS = {"clear": slice(0, 180), "detour": slice(180, 324), "warm": slice(324, 504)}
CLEAR = np.r_[0:180, 324:504]


def real_feedback(rows, initial, probes):
    """Recreate the complete input digest from issued light levels, using actual moves."""
    starts = probes["starts"]
    exact(starts, rows["starts"], "game starts")
    n, limit = len(starts), 12
    totals = array(rows["totals"], (n, limit, 5), np.int32, "command brightness")
    require(((totals >= 0) & (totals <= 64*255)).all(), "Impossible command brightness")
    choices = totals.argmax(-1).astype(np.int8)
    hit = np.zeros(n, np.int16)
    actions = np.full((n, limit), -1, np.int8)
    states = np.full((n, limit+1, 3), -1, np.int16)
    states[:, 0] = starts
    frames = np.empty((n, 24+limit, 64, 64), np.uint8)
    frames[:, :24] = initial
    inputs = hashlib.sha256()
    for t in range(limit):
        active = hit == 0
        require(not totals[~active, t].any(), "Inactive totals")
        inputs.update(np.ascontiguousarray(frames[active, t:t+24]))
        selected = actions[active, t] = choices[active, t]
        new, click = step(states[active, t], selected)
        states[active, t+1] = new
        hit[np.flatnonzero(active)[click]] = t+1
        frames[active, 24+t] = feedback(new, selected, probes["lights"][active, t])
    for name, expected in (("hit", hit), ("actions", actions), ("boards", states),
                           ("history_sha256", np.array(inputs.hexdigest()))):
        exact(rows[name], expected, name)
    exact(rows["predicted"][:, 0], actions[CLEAR, 0], "first frozen command")
    if "forecast" in rows:
        total = read(rows["forecast"])
        exact(total[:, 0], totals[CLEAR, 0], "opening pixels")
        exact(total.argmax(-1).astype(np.int8), rows["predicted"], "eight commands")
        exact(positions(rows["forecast"]), rows["decoded"], "eight boards")
    return hit, states


def horizons(decoded, targets, stop, choices=None, wanted=None):
    """Score by distance to replacement, with a separate denominator for the click command."""
    length = decoded.shape[1]
    before = np.arange(length) < stop[:, None]
    good = (decoded == targets) & before[..., None]
    exact = good.all(-1)
    def count(mask):
        return mask.sum(0).tolist()

    def prefix(mask):
        return count(np.cumsum(~mask, axis=1) == 0)

    scores = dict(boards=count(before), exact=count(exact), prefix=prefix(exact))
    for k, name in enumerate(("cursor", "goal", "block")):
        scores[name] = count(good[..., k])
    if choices is not None:
        through = np.arange(length) <= stop[:, None]
        match = (choices == wanted) & through
        scores.update(commands=count(through), correct=count(match), command_prefix=prefix(match),
                      joint=count(exact & match), joint_prefix=prefix(exact & match))
    return scores


def own(starts, decoded, choices):
    n, length = choices.shape
    states = np.empty((n, length, 3), np.int16)
    live = starts
    stop = np.full(n, length)
    for j in range(length):
        live, click = step(live, choices[:, j])
        states[:, j] = live
        stop[(stop == length) & click] = j
    return horizons(decoded, states, stop)


def counts(probes, hit, states, rows, stop):
    output = {}
    for key, group in GROUPS.items():
        replay = states[group]
        done = hit[group] != 0
        repeated = sum(len(np.unique(cells)) < len(cells) for cells in replay[~done, :, 0])
        reached = (replay[:, :, 0] == replay[:, :1, 1]).any(1)
        score = output[key] = dict(games=len(done), clicks=int(done.sum()),
                                   reached=int(reached.sum()), loop=repeated)
        if key == "detour":
            continue
        section = slice(0, 180) if key == "clear" else slice(180, 360)
        decoded, actions = rows["decoded"][section], rows["predicted"][section]
        score["horizons"] = horizons(decoded, probes["future"], stop, actions, probes["teacher"])
        score["own"] = own(probes["starts"][group], decoded, actions)
        score["first"] = score["horizons"]["correct"][0]
    return output


def exposure(group, play, tick):
    seen = np.concatenate([play["before"][:1], play["after"][:tick]]).astype(int)

    def tally(a):
        result = {}
        for name, s in (("starts", slice(None)), ("cursor_target", slice(2)), ("target_block", slice(1, 3))):
            spec = np.unique(a[:, s], axis=0)
            result[name] = len(spec)
            combined = np.concatenate([spec, seen[:, s]])
            result["seen_"+name] = len(spec) + len(np.unique(seen[:, s], axis=0)) - len(np.unique(combined, axis=0))
        return result

    horizontal = (group[:, 1]//6 == group[:, 2]//6)
    return dict(all=tally(group), horizontal=tally(group[horizontal]), vertical=tally(group[~horizontal]))


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def verify(out, vision):
    with (vision/"Moving/vision_40000.pt").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == VISION, "Wrong frozen vision")
    model = load_checkpoint(vision/"Moving", "Moving", 40000, "cpu")
    predictor = latent_wm.Model(model.cfg).predictor.eval().requires_grad_(False)
    check_stream(out, "demo", model, predictor)
    play = check_stream(out, "play", model, predictor)
    folder = out/"eval"
    probes = load(folder/"probes.npz")
    initial = check_probes(probes, model)
    stop = cursor.distance(*probes["starts"][:180, :2].T)
    summary = json.loads((folder/"summary.json").read_text())
    ceiling = probes["ceiling"]
    seen = horizons(positions(ceiling), probes["future"], stop, read(ceiling).argmax(-1), probes["teacher"])
    require(seen == summary["ceiling"], "Wrong reconstruction scores")
    same = np.repeat(probes["starts"][:180, None], 8, axis=1)
    require(horizons(same, probes["future"], stop) == summary["copy"], "Wrong copy scores")
    idx = [0, 55, 179, 180, 287, 359]
    for phase, ticks in SAVES.items():
        for t in ticks:
            rows = load(folder/f"{phase}_{t}.npz")
            w = weights(out/phase, t)
            require(digest(w) == str(rows["weights_sha256"]), "Wrong frozen weights")
            hit, states = real_feedback(rows, initial, probes)
            measured = counts(probes, hit, states, rows, stop)
            require(measured == summary[phase][str(t)], f"Wrong frozen scores at {phase} {t}")
            if phase == "play":
                exposed = {k: exposure(probes["starts"][GROUPS[k]], play, t) for k in ("clear", "detour")}
                require(exposed == summary["exposure"][str(t)], "Unexpected probe exposure")
            if t == ticks[-1]:
                result, _ = predict(model, predictor, w, initial[CLEAR[idx]])
                close_pixels(result, rows["forecast"][idx], "frozen")
            print(phase, t, "verified clear/detour/warm clicks",
                  *(measured[name]["clicks"] for name in GROUPS), flush=True)
    print("Checked all recorded frozen histories, games, denominators and eight-step counts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vision", type=Path, required=True)
    verify(**vars(parser.parse_args()))
