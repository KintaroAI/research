"""Task 00463. Independent CPU replay of the maze curriculum and fixed games."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from boardvision_verify import cells
from cursor_check import array, distance, require
import eight_verify as check
import eightlong_verify as prior
import latent_wm
from manyblocks_verify import classify
from ratecontrol_check import exact, manifest, verified
from twopass_eval import load_checkpoint


PARENT = "f45c2f9f950735bad8c4f88d4fc8f992b9b1789f84a36f9064e900e7dfdd9e44"
START, END = 500000, 1000000
TESTS = tuple(range(START, END+1, 100000))
STATE = (START, START+500, *TESTS[1:-1], END-500, END)
BITS = 1 << np.arange(36, dtype=np.int64)
ROWS = np.array([-1, 1, 0, 0, 0])
COLS = np.array([0, 0, -1, 1, 0])
INF = 64


def validate(boards):
    c, g, walls = boards.T
    require(((boards[:, :2] >= 0) & (boards[:, :2] < 36)).all()
            and ((walls >= 0) & (walls < 1 << 36)).all()
            and not (walls & (BITS[c] | BITS[g])).any(), "Illegal maze board")


def distances(boards):
    """Relax all traversable cells synchronously, with an impassable border."""
    validate(boards)
    n = len(boards)
    _, goals, masks = boards.T
    padded = np.full((n, 8, 8), INF, np.int16)
    inner = padded[:, 1:-1, 1:-1]
    inner[np.arange(n), goals//6, goals % 6] = 0
    open_cells = ((masks[:, None] & BITS) == 0).reshape(n, 6, 6)
    for _ in range(35):
        vertical = np.minimum(padded[:, :-2, 1:-1], padded[:, 2:, 1:-1])
        horizontal = np.minimum(padded[:, 1:-1, :-2], padded[:, 1:-1, 2:])
        best = np.minimum(vertical, horizontal) + 1
        use = open_cells & (best < inner)
        if not use.any():
            break
        inner[use] = best[use]
    return inner.reshape(n, 36)


def step(boards, actions):
    """Return pre-refresh outcomes and wall contacts. An edge is distinct from a wall."""
    require(((actions >= 0) & (actions < 5)).all(), "Invalid command")
    c, g, masks = boards.T
    y = c//6 + ROWS[actions]
    x = c % 6 + COLS[actions]
    valid = (y >= 0) & (y < 6) & (x >= 0) & (x < 6)
    next_cell = np.where(valid, y*6+x, c)
    contact = (masks & BITS[next_cell]) != 0
    result = boards.copy()
    result[:, 0] = np.where(contact, c, next_cell)
    return result, (actions == 4) & (c == g), contact


def lengths(starts):
    d = distances(starts)
    spans = d[np.arange(len(starts)), starts[:, 0]]
    require(((spans >= 8) & (spans <= 20)).all(), "Wrong shortest path length")
    require((spans > distance(*starts[:, :2].T)).all(), "Route does not require a detour")
    return d, spans


def teacher(boards, d, ix):
    """Check shortest alternatives first, then apply the original tie preference."""
    c, g, masks = boards.T
    remaining = d[ix, c]
    require((remaining < INF).all(), "Unreachable teacher target")
    choices = np.zeros((len(c), 4), bool)
    for k in range(4):
        r, s = c//6+ROWS[k], c % 6+COLS[k]
        nxt = np.clip(r*6+s, 0, 35)
        legal = (0 <= r) & (r < 6) & (0 <= s) & (s < 6) & ((masks & BITS[nxt]) == 0)
        choices[:, k] = legal & (d[ix, nxt] == remaining-1)
    require((choices.any(1) | (c == g)).all(), "Invalid distance map")
    preferred = np.where(g % 6 != c % 6, np.where(c % 6 < g % 6, 3, 2), (g > c).astype(int))
    best = np.where(choices[np.arange(len(c)), preferred], preferred, choices.argmax(1))
    return np.where(c == g, 4, best).astype(np.int8)


def schedule(ids, failures, completed):
    """Group by started maze. Omit the original board and allow one unfinished group."""
    counts = np.bincount(ids[failures], minlength=completed+2)
    require(not counts[0] and (counts <= 1).all(), "Multiple failures or failed original board")
    full = completed//10*10
    require((counts[1:1+full].reshape(-1, 10).sum(1) == 1).all()
            and counts[1+full:].sum() <= 1, "Wrong failure schedule")


def demonstrations(data, last, held):
    n = len(data["actions"])
    before, after = (array(data[k], (n, 3), np.int64, k) for k in ("before", "after"))
    actions = array(data["actions"], (n,), np.int8, "commands")
    hit, failed = (array(data[k], (n,), bool, k) for k in ("hit", "failed"))
    c, g, wall = map(int, last)
    exact(before[0], np.array([c, g, 1 << wall], np.int64), "vm447 final board")
    exact(after[:-1], before[1:], "demonstration continuity")
    validate(before)
    result, success, collision = step(before, actions)
    exact(hit, success, "maze clicks")
    exact(failed, collision, "wall contacts")
    exact(after[:, 0], result[:, 0], "cursor movements")
    exact(after[~hit], result[~hit], "real outcomes")
    starts = after[hit]
    require(len(starts) > 0 and not np.isin(starts[:, 2], held).any(), "Held-out wall pattern")
    require(all(6 <= int(m).bit_count() <= 10 for m in starts[:, 2]), "Wall count")
    d, spans = lengths(starts)
    d = np.concatenate((distances(before[:1]), d))
    ids = hit.cumsum()-hit
    correct = teacher(before, d, ids)
    exact(actions[~failed], correct[~failed], "shortest-path teacher")
    require(not (failed & (before[:, 0] == before[:, 1])).any(), "Failure after reaching goal")
    schedule(ids, failed, len(starts)-1)
    steps = np.bincount(ids[~failed & ~hit], minlength=len(starts)+1)
    exact(steps[1:-1], spans[:-1].astype(steps.dtype), "maze lengths")
    require(steps[-1] <= spans[-1], "Unfinished maze too long")
    exact(data["lights"], check.lights(n, 46302, 4), "demonstration lights")
    print("Verified", n, "new decisions,", len(starts)-1, "completed mazes,",
          int(failed.sum()), "real collisions and", len(np.unique(held)),
          "wall patterns visible in the tests and absent from training", flush=True)
    return spans


def curriculum(data, spans, previous):
    """Count uninterrupted targets by first contact with a click, including the join."""
    def counts(clicks):
        n = len(clicks)-7
        stops = np.flatnonzero(clicks)
        until = np.searchsorted(stops, np.arange(n))
        available = np.r_[stops, len(clicks)][until]-np.arange(n)
        return dict(windows=n, uninterrupted=int((available >= 8).sum()),
                    commands=int((available >= 7).sum()))

    indices = np.flatnonzero(data["hit"])
    boards = data["after"][indices]
    sizes = np.array([int(x).bit_count() for x in boards[:, 2]])
    original = distance(*boards[:-1, :2].T)
    return dict(seen=len(indices), complete=len(indices)-1, full_groups=(len(indices)-1)//10,
                distinct_starts=len(set(map(tuple, boards))), distinct_walls=len(set(boards[:, 2])),
                old_ticks=int(indices[0]+1), remaining_ticks=len(data["hit"])-1-int(indices[-1]),
                mean=float(spans[:-1].mean()), mean_extra=float((spans[:-1]-original).mean()),
                failed=int(data["failed"].sum()), previous=counts(previous),
                lengths={str(i): int((spans[:-1] == i).sum()) for i in range(8, 21)},
                wall_count={str(i): int((sizes == i).sum()) for i in range(6, 11)},
                added=counts(np.r_[previous[-7:], data["hit"]]))


def render(boards, actions, lights):
    """Build each frame from the two-object sprites and the 36 individual wall bits."""
    pixels = check.pictures()[boards[:, 0], boards[:, 1]]
    for j, bit in enumerate(BITS):
        y, x = 17+8*(j//6), 9+8*(j % 6)
        pixels[(boards[:, 2] & bit) != 0, y:y+7, x:x+7] = 122
    for k in range(5):
        x = 8+10*k
        pixels[actions == k, 4:12, x:x+8] = lights[actions == k]
    return pixels


def decode(frames):
    labels = classify(cells(frames))
    values = []
    for selected in ((labels == 1) | (labels == 3), (labels == 2) | (labels == 3)):
        count = selected.sum(-1)
        values.append(np.where(count == 0, -1, np.where(count == 1, selected.argmax(-1), -2)))
    values.append(((labels == 4) * BITS).sum(-1))
    return np.where((labels == 5).any(-1)[..., None], -3, np.stack(values, axis=-1))


def checkpoint(folder, tick):
    if tick != END-500:
        return prior.snapshot(folder, tick)
    with np.load(folder/f"optimizer/{tick}.npz", allow_pickle=False) as state:
        exact(state["steps"], np.int64(tick-7), "last replay clock")
        for key in ("weights", "m", "v"):
            x = array(state[key], (check.WIDTH,), np.float32, key)
            require(np.isfinite(x).all() and np.any(x), "Invalid replay state")
            if key == "v":
                require((x >= 0).all(), "Negative second moment")
        return state["weights"]


def observations(data, start, stop):
    return render(*(data[key][start:stop] for key in ("after", "actions", "lights")))


def film_hash(tail, data):
    h = hashlib.sha256(tail)
    for begin in range(0, len(data["actions"]), 2048):
        h.update(observations(data, begin, begin+2048))
    return h.hexdigest()


def window(tail, data, tick):
    """Restore one window ending at the newest visible outcome, including the old prefix."""
    end = tick-START
    require(1 <= end <= len(data["actions"]), "Invalid continuation tick")
    frames = observations(data, max(end-32, 0), end)
    return frames if end >= 32 else np.concatenate((tail[end-1:], frames))


def training(out, parent, model, net, held):
    folder = out/"demo"
    data = check.load(folder/"stream.npz")
    require(len(data["actions"]) == END-START, "Incomplete stream")
    previous = check.load(parent/"demo/stream.npz")
    tail = check.history(previous, START, 31)
    exact(tail, check.load(parent/"demo/audit.npz")["windows"][-1, 1:], "vm447 history")
    spans = demonstrations(data, previous["after"][-1], held)
    require(curriculum(data, spans, previous["hit"]) == prior.read(out/"curriculum.json"),
            "Exposure counts disagree")
    config = prior.read(folder/"config.json")
    expected = dict(parent=PARENT, original=check.INITIAL, start=START, stop=END, rate=3.e-5,
                    vision=check.VISION, world=46301, light=46302, held=46303, held_light=46304,
                    video=film_hash(tail, data))
    require(all(config[k] == v for k, v in expected.items()), "Changed settings or training pixels")
    audit = check.load(folder/"audit.npz")
    ticks = audit["ticks"]
    require(ticks.dtype.kind in "iu" and (np.diff(ticks.astype(int)) > 0).all()
            and np.array_equal(ticks[:32], START+np.arange(1, 33))
            and ticks[-1] == END and set(STATE[1:]).issubset(ticks), "Missing audit ticks")
    for t, actual in zip(ticks, audit["windows"], strict=True):
        exact(window(tail, data, int(t)), actual, f"training window {t}")
    losses = np.load(folder/"losses.npy", allow_pickle=False)
    array(losses, (END-START, 2), np.float32, "loss log")
    require(np.isfinite(losses).all() and (losses >= 0).all() and (losses[:, 1] <= 1).all(),
            "Invalid training losses")
    hashes, delta = {}, []
    for tick in STATE:
        w = checkpoint(parent/"demo" if tick == START else folder, tick)
        hashes[tick] = check.digest(w)
        if tick < END:
            inputs = window(tail, data, tick+1)
            _, terms = check.predict(model, net, w, inputs[None])
            delta.append(abs(losses[tick-START]-np.asarray(terms)))
    require(np.max(delta) < .0002, "Different CPU losses")
    require(len(set(hashes.values())) == len(STATE), "Repeated checkpoint")
    print("Verified", len(ticks), "training windows, including seven open forecasts,",
          len(hashes), "Adam states and", len(delta), "CPU losses. Largest differences",
          np.max(delta, axis=0), flush=True)
    return hashes


def path(starts, actions, d):
    """No refresh is possible in the first eight decisions on these mazes."""
    n, steps = actions.shape
    ids = np.arange(n)
    current = starts
    states = np.empty((n, steps, 3), np.int64)
    optimal = np.empty_like(actions, dtype=bool)
    for j, command in enumerate(actions.T):
        result, hit, _ = step(current, command)
        require(not hit.any(), "Early maze refresh")
        states[:, j] = result
        optimal[:, j] = d[ids, current[:, 0]]-d[ids, result[:, 0]] == 1
        current = result
    return states, optimal


def horizon_flags(probes, d, frames, saved=None):
    n = len(d)
    array(frames, (n, 8, 64, 64), np.uint8, "opening forecast")
    actions = check.read(frames).argmax(-1).astype(np.int8)
    decoded = decode(frames)
    proposed, optimal = path(probes["starts"], actions, d)
    if saved is not None:
        for key, expected in (("predicted", actions), ("decoded", decoded),
                              ("proposed", proposed), ("optimal", optimal)):
            exact(saved[key], expected, key)
    equal = decoded == probes["future"]
    matched = equal.all(-1)
    commands = actions == probes["teacher"]
    own = (decoded == proposed).all(-1)
    flags = dict(cursor=equal[:, :, 0], goal=equal[:, :, 1], walls=equal[:, :, 2],
                 teacher=commands, exact=matched, joint=matched & commands,
                 optimal=optimal, own=own, route=optimal & own)
    for key in ("teacher", "exact", "joint", "optimal", "own", "route"):
        flags[key+"_prefix"] = np.cumsum(~flags[key], axis=1) == 0
    return flags


def live(probes, d, rows):
    """Rebuild all decisions and input hashes from the command-strip pixels."""
    n = len(d)
    frames = array(rows["live"], (n, 32, 64, 64), np.uint8, "live predictions")
    exact(frames[:, 0], rows["forecast"][:, 0], "issued first move")
    starts = probes["starts"]
    exact(starts, rows["starts"], "test starts")
    history = probes["history"].copy()
    digest = hashlib.sha256()
    ix = np.arange(n)
    position = starts.copy()
    span = d[ix, starts[:, 0]].astype(int)
    commands = np.full((n, 32), -1, np.int8)
    after = np.full((n, 32, 3), -1, np.int64)
    counts = np.zeros((n, 4), int)
    hits = np.zeros(n, np.int16)
    reached = np.zeros(n, bool)
    for j in range(32):
        active = np.flatnonzero(hits == 0)
        require(not frames[hits != 0, j].any(), "Prediction after click")
        digest.update(history[active])
        issued = commands[active, j] = check.read(frames[active, j]).argmax(-1).astype(np.int8)
        before = position[active]
        result, success, _ = step(before, issued)
        hits[active[success]] = j+1
        after[active, j] = position[active] = result
        reached[active] |= result[:, 0] == result[:, 1]
        stationary = (before[:, 0] == result[:, 0]) & ~success
        progress = d[active, before[:, 0]]-d[active, result[:, 0]] == 1
        counts[active] += np.stack((stationary, stationary & (issued != 4),
                                    stationary & (issued == 4), progress | success), axis=1)
        history[active, :-1] = history[active, 1:]
        history[active, -1] = render(result, issued, probes["lights"][active, j])
    for key, expected in (("hit", hits), ("after", after), ("actions", commands),
                          ("history_sha256", np.array(digest.hexdigest()))):
        exact(rows[key], expected, key)
    stalls, blocked, misses, optimal = counts.T
    end = d[ix, position[:, 0]].astype(int)
    return dict(clicks=hits > 0, reached=reached, shortest=hits == span+1,
                excess=np.where(hits > 0, hits-span-1, 0), decisions=np.where(hits > 0, hits, 32),
                stalls=stalls, blocked=blocked, stalled=stalls > 0, misses=misses, optimal=optimal,
                start_distance=span, end_distance=end, reduction=span-end)


def recovery(probes, d, frames):
    starts = probes["recovery_starts"]
    array(frames, (len(d), 8, 64, 64), np.uint8, "recovery predictions")
    command = check.read(frames[:, 0]).argmax(-1)
    prior_command = check.read(probes["recovery"][:, -1]).argmax(-1)
    result, clicked, _ = step(starts, command)
    moved = result[:, 0] != starts[:, 0]
    ix = np.arange(len(d))
    closer = d[ix, starts[:, 0]]-d[ix, result[:, 0]] == 1
    return dict(optimal=closer | clicked, teacher=command == teacher(starts, d, ix),
                moved=moved, repeat=command == prior_command, blocked=~moved & (command != 4),
                misses=(command == 4) & ~clicked)


def totals(readings, selected):
    return {key: value[selected].sum(0).tolist() for key, value in readings.items()}


def reports(probes, d, rows, baseline):
    horizons = horizon_flags(probes, d, rows["forecast"], rows)
    closed = live(probes, d, rows)
    after = recovery(probes, d, rows["recovery"])
    indicators = {key: value for key, value in horizons.items() if key.endswith("_prefix")}
    indicators.update(clicks=closed["clicks"], shortest=closed["shortest"], recovery=after["optimal"])
    if baseline is None:
        baseline = indicators
    summary, paired = {}, {}
    spans = closed["start_distance"]
    for key, lo, hi in (("all", 8, 20), ("8-11", 8, 11), ("12-15", 12, 15), ("16-20", 16, 20)):
        ids = (lo <= spans) & (spans <= hi)
        summary[key] = dict(games=int(ids.sum()), horizons=totals(horizons, ids),
                            play=totals(closed, ids), recovery=totals(after, ids))
        paired[key] = {k: prior.paired_counts(baseline[k][ids], y[ids], True)
                       for k, y in indicators.items()}
    return summary, paired, baseline


def history(probes, lamps):
    """Read back the actual pixels in the lead-in, including the click revealing each start."""
    n = len(lamps)
    films = array(probes["history"], (n, 24, 64, 64), np.uint8, "lead-in")
    states = decode(films)
    validate(states.reshape(-1, 3))
    commands = check.read(films).argmax(-1).astype(np.int8)
    pictures = render(states.reshape(-1, 3), commands.ravel(), lamps[:, :24].reshape(-1, 8, 8))
    exact(pictures.reshape(films.shape), films, "lead-in images")
    exact(states[:, -1], probes["starts"], "opening scene")
    require((commands[:, -1] == 4).all(), "Missing opening click")
    # Every visible transition after the first picture must be an optimal demonstration.
    before = states[:, :-1].reshape(-1, 3)
    after = states[:, 1:].reshape(-1, 3)
    actions = commands[:, 1:].ravel()
    exact(actions, teacher(before, distances(before), np.arange(len(before))), "lead-in commands")
    result, clicked, _ = step(before, actions)
    exact(result[:, 0], after[:, 0], "lead-in cursor")
    exact(result[~clicked], after[~clicked], "lead-in scene")
    lengths(after[clicked])
    scenes = np.concatenate((states[:, 0, 2], after[clicked, 2]))
    require(len(np.unique(scenes)) == len(scenes), "Repeated lead-in wall pattern")
    return scenes


def fixed_inputs(probes):
    n = 288
    starts = array(probes["starts"], (n, 3), np.int64, "held mazes")
    d, spans = lengths(starts)
    require(np.bincount(spans)[8:].tolist() == [24]*8 + [20, 19, 19, 19, 19], "Unbalanced tests")
    lamps = check.lights(n*57, 46304, 4).reshape(n, 57, 8, 8)
    exact(probes["lights"], lamps[:, 24:56], "game lights")
    held = history(probes, lamps)
    current = starts.copy()
    targets = array(probes["recovery_starts"], (n, 3), np.int64, "recovery scenes")
    validate(targets)
    exact(starts[:, 1:], targets[:, 1:], "recovery maze")
    ix = np.arange(n)
    lag = spans-d[ix, targets[:, 0]]
    require(((lag >= 0) & (lag < spans)).all(), "Recovery outside teacher path")
    recovery_frames = array(probes["recovery"], (n, 24, 64, 64), np.uint8, "recovery inputs")
    attempted = check.read(recovery_frames[:, -1]).argmax(-1)
    _, _, blocked = step(targets, attempted)
    require(blocked.all(), "Recovery without a wall collision")
    expected = probes["history"].copy()
    for j in range(max(8, int(lag.max())+1)):
        actions = teacher(current, d, ix)
        result, _, _ = step(current, actions)
        if j < 8:
            exact(probes["teacher"][:, j], actions, "teacher tie-break")
            exact(probes["future"][:, j], result, "true future")
        at_contact = lag == j
        exact(current[at_contact], targets[at_contact], "recovery cursor")
        next_frame = np.where(at_contact[:, None], current, result)
        choices = np.where(at_contact, attempted, actions)
        active = lag >= j
        expected[active, :-1] = expected[active, 1:]
        expected[active, -1] = render(next_frame[active], choices[active], lamps[active, 24+j])
        current = result
    exact(recovery_frames, expected, "recovery histories")
    return d, held


@torch.inference_mode()
def ceiling(folder, probes, d, model):
    stored = check.load(folder/"vision.npz")
    frames = render(probes["future"].reshape(-1, 3), probes["teacher"].ravel(),
                    probes["lights"][:, :8].reshape(-1, 8, 8)).reshape(-1, 8, 64, 64)
    exact(frames, stored["target"], "reference frames")
    exact(decode(frames), probes["future"], "reference boards")
    exact(check.read(frames).argmax(-1).astype(np.int8), probes["teacher"], "reference commands")
    for start in range(0, len(frames), 32):
        batch = torch.from_numpy(frames[start:start+32])
        restored = model.paint(model.codes(batch))
        pixels = restored.mul(255).round().clamp(0, 255).byte().numpy()
        check.close_pixels(pixels, stored["ceiling"][start:start+32], "maze reconstruction")
    return totals(horizon_flags(probes, d, stored["ceiling"]), slice(None))


def samples(model, net, w, probes, rows, earlier, history):
    """Check both fixed inputs in each length band, old games and later feedback."""
    selected = [0, 95, 96, 191, 192, 287]
    inputs = [probes["history"][selected], probes["recovery"][selected],
              history[[0, 179, 180, 323, 324, 503]]]
    frames = [rows["forecast"][selected], rows["recovery"][selected],
              earlier["forecast"][[0, 179]], earlier["detour_forecast"][[0, -1]],
              earlier["forecast"][[180, 359]]]
    generated, _ = check.predict(model, net, w, np.concatenate(inputs))
    maximum = check.close_pixels(generated, np.concatenate(frames), "opening probes")
    past, saved = [], []
    for k in (8, 16, 24, 31):
        live_ids = np.flatnonzero(rows["actions"][:, k] != -1)
        if not len(live_ids):
            continue
        i = live_ids[0]
        observed = render(rows["after"][i, :k], rows["actions"][i, :k], probes["lights"][i, :k])
        past.append(np.concatenate((probes["history"][i], observed))[-24:])
        saved.append(rows["live"][i, k])
    generated, _ = check.predict(model, net, w, np.stack(past))
    return max(maximum, check.close_pixels(generated[:, 0], np.stack(saved), "real feedback"))


def evaluation(out, parent, old, model, net, probes, d, hashes):
    folder = out/"eval"
    results = prior.read(folder/"summary.json")
    require(ceiling(folder, probes, d, model) == results["ceiling"], "Vision scores")
    legacy = check.load(old/"eval/probes.npz")
    history = check.check_probes(legacy, model)
    limit = distance(*legacy["starts"][:180, :2].T)
    baseline = None
    for tick in TESTS:
        key = str(tick)
        rows = check.load(folder/f"demo_{tick}.npz")
        earlier = check.load(folder/f"old_{tick}.npz")
        if tick == START:
            previous = check.load(parent/f"eval/demo_{tick}.npz")
            require(earlier.keys() == previous.keys(), "Missing vm447 fields")
            for name, value in previous.items():
                exact(earlier[name], value, "vm447 "+name)
        require(all(str(x["weights_sha256"]) == hashes[tick] for x in (rows, earlier)),
                "Different evaluation predictor")
        hit, actual = check.real_feedback(earlier, history, legacy)
        prior_moves = check.read(earlier["detour_forecast"][:, 0])
        exact(prior_moves, earlier["totals"][check.GROUPS["detour"], 0], "old detour choices")
        retention = check.counts(legacy, hit, actual, earlier, limit)
        require(retention == results["retention"][key], "Original test scores "+key)
        summary, paired, baseline = reports(probes, d, rows, baseline)
        require(summary == results["demo"][key], "Maze scores "+key)
        require(paired == results["paired"][key], "Paired outcomes "+key)
        w = check.weights((parent if tick == START else out)/"demo", tick)
        delta = samples(model, net, w, probes, rows, earlier, history)
        item = summary["all"]
        print(tick, "verified optimal eights", item["horizons"]["optimal_prefix"][-1],
              "maze clicks", item["play"]["clicks"], "optimal recovery", item["recovery"]["optimal"],
              "warm clicks", retention["warm"]["clicks"], "CPU pixel difference", delta, flush=True)


def verify(out, parent, old, vision):
    files = manifest(parent, PARENT)
    for key in ("demo/stream.npz", "demo/audit.npz", "demo/weights/500000.npy",
                "demo/optimizer/500000.npz", "eval/demo_500000.npz"):
        verified(parent, files, key)
    verified(old, manifest(old, prior.PARENT), "eval/probes.npz")
    with (vision/"Moving/vision_40000.pt").open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == check.VISION, "Wrong vision")
    model = load_checkpoint(vision/"Moving", "Moving", 40000, "cpu")
    net = latent_wm.Model(model.cfg).predictor.eval().requires_grad_(False)
    probes = check.load(out/"probes.npz")
    d, held = fixed_inputs(probes)
    hashes = training(out, parent, model, net, held)
    evaluation(out, parent, old, model, net, probes, d, hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("out", "parent", "old", "vision"):
        parser.add_argument("--"+field, type=Path, required=True)
    verify(**vars(parser.parse_args()))
