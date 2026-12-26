"""Task 00464. Recompute the frozen decisions, paired trials and scores on CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from cursor_check import array, require
import eight_verify as check
import latent_wm
import mazecursor
import mazecursor_verify as maze
from ratecontrol_check import exact, manifest, verified
from twopass_eval import load_checkpoint


PARENT = "9acb9a48aa803598934d719095a948db184223c20b80c7f954cfef24d58a5dbd"
ARMS = dict(Greedy=0., T010=.01, T025=.025, T050=.05, T075=.075, T100=.10, T150=.15)
COUNT, BUDGET = 12000, 32


def old_walls(parent, files):
    """Check prior exclusions, including ten lead-ins cropped from the vm448 inputs."""
    with np.load(verified(parent, files, "demo/stream.npz"), allow_pickle=False) as data:
        train = np.unique(data["after"][:, 2])
    with np.load(verified(parent, files, "probes.npz"), allow_pickle=False) as p:
        observed = set(maze.decode(p["history"])[:, :, 2].ravel())
    _, held = mazecursor.held_layouts()
    require(len(held) == 899 and len(observed) == 889 and observed <= held, "Wrong vm448 tests")
    return set(train) | held


def histories(data, excluded):
    """Independently check every visible transition with reverse distance maps."""
    n = len(data["starts"])
    starts = array(data["starts"], (n, 3), np.int64, "starts")
    past = array(data["past"], (n, 24, 3), np.int64, "lead-in scenes")
    actions = array(data["commands"], (n, 24), np.int8, "lead-in commands")
    exact(past[:, -1], starts, "last history frame")
    require(((actions >= 0) & (actions <= 4)).all() and (actions[:, -1] == 4).all(),
            "Invalid commands or missing final click")
    maze.validate(past.reshape(-1, 3))
    begins = actions == 4
    begins[:, 0] = True
    scenes = past[begins]
    masks = set(scenes[:, 2])
    require(len(masks) == len(scenes), "Duplicate trial or lead-in mask")
    require(not masks.intersection(excluded), "Overlap with vm448")
    require(all(6 <= int(m).bit_count() <= 10 for m in masks), "Invalid wall count")
    maps = maze.distances(scenes)
    ids = begins.ravel().cumsum().reshape(n, 24)-1
    before = past[:, :-1].reshape(-1, 3)
    after = past[:, 1:].reshape(-1, 3)
    selected = actions[:, 1:].ravel()
    exact(maze.teacher(before, maps, ids[:, :-1].ravel()), selected, "lead-in teacher")
    actual, clicked, _ = maze.step(before, selected)
    exact(actual[:, 0], after[:, 0], "lead-in cursor")
    exact(actual[~clicked], after[~clicked], "lead-in movement")
    # The first command is visible, but the preceding image has already been trimmed.
    # For a move its source is unique because the lead-in teacher never bumps a wall.
    moves = actions[:, 0] != 4
    a = actions[moves, 0]
    origin = past[moves, 0].copy()
    origin[:, 0] -= 6*maze.ROWS[a]+maze.COLS[a]
    maze.validate(origin)
    exact(maze.teacher(origin, maps, ids[moves, 0]), a, "first teacher choice")
    exact(maze.step(origin, a)[0], past[moves, 0], "first teacher move")
    revealed = actions == 4
    first = past[revealed]
    spans = maps[ids[revealed], first[:, 0]]
    require(((spans >= 8) & (spans <= 20) & (spans > maze.distance(*first[:, :2].T))).all(),
            "Wrong length or no detour")
    d = maps[ids[:, -1]]
    exact(data["lengths"], d[np.arange(n), starts[:, 0]], "shortest distances")
    return d, len(masks)


def inputs(data, excluded):
    n = COUNT
    require(len(data["starts"]) == n, "Incomplete sweep")
    d, count = histories(data, excluded)
    # Each half has independent trials from every length, in the same proportions.
    part = np.arange(n//6)
    expected = np.concatenate([np.tile(lo+part % size, 2) for lo, size in ((8, 4), (12, 4), (16, 5))])
    exact(data["lengths"], expected.astype(np.int16), "balanced lengths")
    exact(data["confirm"], np.repeat([False, True]*3, n//6), "second halves")
    values = np.random.default_rng(46403).random((n, BUDGET))
    exact(data["uniform"], values, "common draws")
    lamps = check.lights(n*56, 46402, 4).reshape(n, 56, 8, 8)
    exact(data["lights"], lamps, "matched executed lights")
    print("Verified", n, "new starts and", count-n, "visible lead-in wall patterns,",
          "all teacher histories, shortest distances, shared draws and lamp pixels", flush=True)
    return d


def commands(totals, uniforms, temperature):
    """Test each draw against cumulative unnormalized masses, including exact boundaries."""
    require((totals <= 64*255).all(), "Invalid lamp sum")
    if temperature == 0:
        return totals.argmax(-1).astype(np.int8)
    values = totals.astype(np.float64)
    masses = np.exp((values-values.max(-1, keepdims=True))/(255*64*temperature))
    cumulative = np.cumsum(masses, axis=-1)
    threshold = uniforms*cumulative[..., -1]
    return (cumulative[..., :-1] <= threshold[..., None]).sum(-1).astype(np.int8)


def replay(inputs, d, rows, temperature):
    """Regenerate commands from the five square sums and move the cursor one tick at a time."""
    starts = inputs["starts"]
    n = len(starts)
    ix = np.arange(n)
    sums = array(rows["totals"], (n, BUDGET, 5), np.uint16, "recorded brightness")
    chosen = commands(sums, inputs["uniform"], temperature)
    direction = sums.argmax(-1)
    actions = np.full((n, BUDGET), -1, np.int8)
    cells = np.full_like(actions, -1)
    clicked = np.zeros(n, np.int16)
    reached = np.zeros(n, bool)
    blocked = np.zeros_like(cells, bool)
    mistakes = np.zeros_like(blocked)
    moved = np.zeros_like(blocked)
    optimal = np.ones(n, bool)
    current = starts.copy()
    for t in range(BUDGET):
        ids = ix[clicked == 0]
        require(not sums[clicked != 0, t].any(), "Nonzero observations after click")
        before = current[ids]
        a = actions[ids, t] = chosen[ids, t]
        after, hit, _ = maze.step(before, a)
        cells[ids, t] = after[:, 0]
        current[ids] = after
        moved[ids, t] = before[:, 0] != after[:, 0]
        blocked[ids, t] = (a < 4) & ~moved[ids, t]
        mistakes[ids, t] = (a == 4) & ~hit
        reached[ids] |= after[:, 0] == after[:, 1]
        clicked[ids[hit]] = t+1
        if t < 8:
            require(not hit.any(), "Impossible early click")
            optimal[ids] &= d[ids, before[:, 0]]-d[ids, after[:, 0]] == 1
    exact(rows["actions"], actions, "sampled commands")
    exact(rows["after"], cells, "cursor trace")
    exact(rows["hit"], clicked, "completion times")
    changed = (actions >= 0) & (actions != direction)
    stalled = blocked | mistakes
    contacts = blocked[:, :-1]
    repeated = actions[:, 1:] == actions[:, :-1]
    seen = contacts.cumsum(1)
    first = contacts & (seen == 1)
    later = ((seen > 0) & moved[:, 1:]).any(1)
    wins = clicked != 0
    least = inputs["lengths"]+1
    return dict(clicks=wins, reached=reached, shortest=clicked == least,
                excess=np.where(wins, clicked-least, 0), eight=optimal,
                decisions=(actions >= 0).sum(1), changed=changed.sum(1),
                changed_games=changed.any(1), blocked=blocked.sum(1), misses=mistakes.sum(1),
                stalls=stalled.sum(1), stalled=stalled.any(1), contacts=contacts.sum(1),
                repeats=(contacts & repeated).sum(1), first_contact=first.any(1),
                repeated_immediately=(first & repeated).any(1), moved_later=later,
                clicked_later=first.any(1) & wins)


def differences(greedy, other):
    """Treat the two outcomes on each board as one observation."""
    n = len(greedy)
    diff = 100.*(other.astype(int)-greedy.astype(int))
    mean = diff.mean().item()
    half = 1.959963984540054*diff.std(ddof=1).item()/n**.5
    return dict(both=int((greedy & other).sum()), rescued=int((diff > 0).sum()),
                lost=int((diff < 0).sum()), neither=int((~greedy & ~other).sum()),
                delta_pp=round(mean, 6), low_pp=round(mean-half, 6), high_pp=round(mean+half, 6))


def split(scores, greedy, inputs):
    spans = inputs["lengths"]
    groups = dict(all=spans > 0, selection=~inputs["confirm"], confirm=inputs["confirm"])
    for lo, hi in ((8, 11), (12, 15), (16, 20)):
        groups[f"{lo}-{hi}"] = (lo <= spans) & (spans <= hi)
    results = {}
    for group, keep in groups.items():
        counts = {name: int(values[keep].sum()) for name, values in scores.items()}
        counts["games"] = int(keep.sum())
        counts["paired"] = differences(greedy[keep], scores["clicks"][keep])
        results[group] = counts
    return results


def select(arms):
    return max((key for key in ARMS if ARMS[key] > 0),
               key=lambda k: (arms[k]["selection"]["clicks"], -ARMS[k]))


def prefixes(rows, earlier):
    """The choice at the first differing tick must still use identical scores."""
    new = rows["actions"] >= 0
    for a, sums in earlier:
        same = np.ones_like(new)
        same[:, 1:] = np.logical_and.accumulate(a[:, :-1] == rows["actions"][:, :-1], axis=1)
        matches = (sums == rows["totals"]).all(2)
        require(matches[same].all(), "Different predictions on identical prefixes")
        new[same] = False
    return int(new.sum())


def hand(data, rows, i, tick):
    """All 24 frames ending immediately before a zero-indexed decision."""
    require(0 <= tick < BUDGET and rows["actions"][i, tick] >= 0, "Inactive forecast")
    boards = np.tile(data["starts"][i], (tick, 1))
    boards[:, 0] = rows["after"][i, :tick]
    recent = np.concatenate((data["past"][i], boards))[-24:]
    actions = np.concatenate((data["commands"][i], rows["actions"][i, :tick]))[-24:]
    return maze.render(recent, actions, data["lights"][i, tick:tick+24])


def compare_forecasts(computed, saved, draws, temperature):
    # Unlike vm448, the archive stores 64-pixel totals, not individual pixels.
    # A one-level shift in each pixel can accumulate within a square.
    error = abs(computed.astype(np.int32)-saved.astype(np.int32))
    require(error.max() <= 64 and error.mean() <= 2, "CPU and GPU brightness disagree")
    exact(computed.argmax(-1), saved.argmax(-1), "CPU greedy choice")
    exact(commands(computed, draws, temperature), commands(saved, draws, temperature),
          "CPU sampled choice")
    return int(error.max())


def forecasts(data, rows, model, net, weights, temperature):
    """Compare complete-window CPU inference to GPU lamp sums on every route length band."""
    jobs = []
    for trial_ids in np.array_split(np.arange(COUNT), 6):
        for tick in (0, 7, 16, 31):
            live = trial_ids[rows["actions"][trial_ids, tick] >= 0]
            if len(live):
                jobs.append((int(live[0]), tick))
    frames = np.stack([hand(data, rows, i, t) for i, t in jobs])
    generated, _ = check.predict(model, net, weights, frames)
    expected = np.stack([rows["totals"][i, t] for i, t in jobs])
    draws = np.array([data["uniform"][i, t] for i, t in jobs])
    return len(jobs), compare_forecasts(check.read(generated[:, 0]), expected, draws, temperature)


def verify(out, parent, vision):
    files = manifest(parent, PARENT)
    key = "demo/weights/1000000.npy"
    weights = np.load(verified(parent, files, key), allow_pickle=False)
    verified(parent, files, "demo/optimizer/1000000.npz")
    exact(weights, maze.prior.snapshot(parent/"demo", 1000000), "vm448 predictor")
    digest = check.digest(weights)
    with (vision/"Moving/vision_40000.pt").open("rb") as file:
        require(hashlib.file_digest(file, "sha256").hexdigest() == check.VISION, "Wrong vision")
    config = json.loads((out/"config.json").read_text())
    expected = dict(trials=COUNT, budget=BUDGET, parent=PARENT, weights_sha256=digest,
                    temperatures=ARMS, updates=0, vision=check.VISION, batch=256, chunk=600)
    require(all(config[k] == x for k, x in expected.items()) and 0 <= config["max_pixel_difference"] <= 1,
            "Unexpected configuration")
    data = check.load(out/"inputs.npz")
    d = inputs(data, old_walls(parent, files))
    model = load_checkpoint(vision/"Moving", "Moving", 40000, "cpu")
    net = latent_wm.Model(model.cfg).predictor.eval().requires_grad_(False)
    earlier, arms, count = [], {}, 0
    for arm, value in ARMS.items():
        rows = check.load(out/f"run/{arm}.npz")
        require(str(rows["weights_sha256"]) == digest, "Different predictor")
        results = replay(data, d, rows, value)
        count += prefixes(rows, earlier)
        earlier.append((rows["actions"], rows["totals"]))
        if value == 0:
            baseline = results["clicks"]
        arms[arm] = split(results, baseline, data)
        size, delta = forecasts(data, rows, model, net, weights, value)
        print(arm, "verified clicks", arms[arm]["all"]["clicks"], "and",
              size, "CPU forecasts. Largest lamp sum difference", delta, flush=True)
    require(count == config["shared_predictions"], "Unexpected shared forecast count")
    selected = select(arms)
    saved = json.loads((out/"summary.json").read_text())
    require(saved == dict(arms=arms, selected=selected), "Incorrect scores or selected temperature")
    print("Verified", count, "distinct predictions and all paired scores.",
          "Selected", selected, "confirmation", arms[selected]["confirm"]["paired"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("out", "parent", "vision"):
        parser.add_argument("--"+field, type=Path, required=True)
    verify(**vars(parser.parse_args()))
