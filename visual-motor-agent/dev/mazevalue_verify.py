"""Task 00477. Replay the click returns and independently recover and apply the path scorer."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from cursor_check import array, require
import eight_verify as check
import mazecursor
import mazecursor_verify as maze
import mazeplan_verify as plan
import paired_verify as prior
from ratecontrol_check import exact, manifest, verified


FIRST = "0a5895326249a818e14ca9687c5cb350347c8b411bd48be268d69eb9359da63b"
COUNT, TRAIN = 1024, 768


def layouts(first, parent, rows):
    """Check independence at the level of wall patterns, including historical mazes."""
    _, held = mazecursor.held_layouts()
    require(len(held) == 899, "Unexpected held-out set")
    excluded = set(held)
    for root, sha in ((first, FIRST), (parent, plan.PARENT)):
        path = verified(root, manifest(root, sha), "demo/stream.npz")
        with np.load(path, allow_pickle=False) as z:
            for key in ("before", "after"):
                excluded.update(np.unique(z[key][:, 2]).tolist())
    require(len(excluded) == 46841, "Unexpected walls in prior streams")
    starts, burn = rows["starts"], rows["burn"]
    require(len(set(starts[:, 2])) == COUNT and excluded.isdisjoint(starts[:, 2]),
            "Repeated or held maze")
    maze.lengths(starts)
    require(all(6 <= int(mask).bit_count() <= 10 for mask in starts[:, 2]), "Wrong wall count")
    rng = random.Random(47701)
    for i in range(COUNT):
        state, _ = mazecursor.layout(rng, rng.randrange(36), rng.randint(8, 20), excluded)
        excluded.add(state[2])
        require(tuple(starts[i]) == state and burn[i] == rng.randrange(20), "Wrong seed or maze order")


def validate(rows):
    for name in ("starts", "origin"):
        array(rows[name], (COUNT, 3), np.int64, name)
    array(rows["burn"], (COUNT,), np.int8, "burn")
    array(rows["warm"], (COUNT, 19), np.int8, "warm")
    array(rows["policy"], (COUNT, 64, 64), np.uint8, "policy")
    for name in ("branches", "cursors", "goals"):
        x = array(rows[name], (COUNT, 5, 4), np.int8, name)
        lo, hi = (0, 5) if name == "branches" else (-3, 36)
        require(((lo <= x) & (x < hi)).all(), "Invalid "+name)
    array(rows["actions"], (COUNT, 5, 32), np.int8, "actual commands")
    array(rows["hit"], (COUNT, 5), np.int16, "actual click times")
    array(rows["features"], (COUNT, 5, 28), np.float64, "features")
    array(rows["weights"], (28,), np.float64, "scorer")
    require(np.isfinite(rows["weights"]).all(), "Invalid scorer")
    for k in ("branches", "actions"):
        require((rows[k][:, :, 0] == np.arange(5)).all(), "Missing one of the five first commands")


def warmup(rows):
    """A greedy successful click ends warm-up immediately before executing that command."""
    current = rows["starts"].copy()
    warm = rows["warm"]
    n = np.count_nonzero(warm >= 0, axis=1)
    require(((rows["burn"] >= n) & (rows["burn"] <= warm.shape[1])).all(), "Invalid warm-up length")
    for t, action in enumerate(warm.T):
        use = n > t
        require((action[~use] == -1).all(), "Invalid warm-up padding")
        current[use], success, _ = plan.move(current[use], action[use])
        require(not success.any(), "Warm-up executed a successful click")
    exact(current, rows["origin"], "burn-in origin")
    stop = n < rows["burn"]
    require(((current[stop, 0] == current[stop, 1]) & (prior.choose(rows["policy"][stop]) == 4)).all(),
            "Warm-up stopped without a winning click")
    return n


def returns(origin, actions, hit):
    """Assign rewards only after simulating all compulsory starts and their greedy continuations."""
    flat = actions.reshape(-1, actions.shape[-1])
    _, times, _ = plan.simulator(np.repeat(origin, 5, axis=0), flat)
    exact(hit, times.reshape(len(origin), 5), "actual first successful clicks")
    result = np.zeros_like(hit, dtype=np.float64)
    for step in range(1, actions.shape[-1]+1):
        result[hit == step] = .95**(step-1)
    return result


def features(starts, paths, cursors, goals):
    """Construct the seven binary observations for each imagined step in temporal order."""
    output = np.zeros((*paths.shape, 7), np.float64)
    for i, (cell, target, _) in enumerate(starts):
        for a in range(5):
            c, g = cell, target
            visited = {c}
            for j, action in enumerate(paths[i, a]):
                dest, end_goal = cursors[i, a, j], goals[i, a, j]
                row = output[i, a, j]
                if action == 4:
                    if c >= 0 and c == g:
                        row[0] = 1
                        break
                    row[1] = 1
                elif min(c, dest) < 0:
                    row[2] = 1
                elif dest == c:
                    row[3] = 1
                else:
                    row[4 if dest in visited else 5] = 1
                    row[6] = dest == end_goal
                if dest >= 0:
                    visited.add(dest)
                c, g = dest, end_goal
    return output.reshape(*paths.shape[:2], -1)


def center(x):
    return x-x.sum(1, keepdims=True)/5


def fit(x, rewards, train=TRAIN):
    """Solve the unit-penalty regression as an augmented least-squares problem."""
    dim = x.shape[-1]
    design = np.vstack((center(x[:train]).reshape(-1, dim), np.eye(dim)))
    response = np.r_[center(rewards[:train]).ravel(), np.zeros(dim)]
    return np.linalg.lstsq(design, response, rcond=None)[0]


def predict_values(x, weights):
    return np.sum(center(x)*weights, axis=-1).astype(np.float32)


def rank(values, policy):
    """Order alternatives by predicted return, then by brightness and UDLRC."""
    sums = check.read(policy)
    winners = values == values.max(-1, keepdims=True)
    return np.where(winners, sums, -1).argmax(-1).astype(np.int8)


def deployment(out, starts, weights):
    """Rebuild every open-test feature from dream traces and the current cursor and ring."""
    rows = check.load(out/"value.npz")
    plan.layout("value", rows)
    actions = rows["actions"]
    active = actions >= 0
    after, hit, _ = plan.simulator(starts, actions)
    exact(rows["after"], after, "deployment outcomes")
    exact(rows["hit"], hit, "deployment hits")
    before = np.column_stack((starts[:, None], after[:, :-1]))
    x = features(before[active], *(rows[k][active] for k in ("branches", "cursors", "goals")))
    values = predict_values(x, weights)
    exact(rows["values"][active], values, "deployed centered estimates")
    exact(actions[active], rank(values, rows["policy"][active]), "deployed winner")
    return len(values)


def feedback(history, current, action, light):
    """Append the issued command on the old board and the true simulator result."""
    nxt, _, _ = plan.move(current, action)
    command = maze.render(current, action, light)
    result = maze.render(nxt, action, light)
    return np.concatenate((history[:, 2:], command[:, None], result[:, None]), axis=1), nxt


def cpu(models, rows, n):
    """Check actual histories, proposals and counterfactual continuations across both splits."""
    calls = 0

    def predict(history):
        nonlocal calls
        calls += len(history)
        return np.concatenate([check.predict(*models, history[i:i+16])[0][:, 0]
                               for i in range(0, len(history), 16)])

    light = check.lights(COUNT*51, 47702, 4).reshape(COUNT, 51, 8, 8)
    cursor = rows["starts"].copy()
    blank = maze.render(cursor, np.full(COUNT, -1), light[:, 0])
    histories = np.repeat(blank[:, None], 24, axis=1)
    sample = np.array([0, 31, 160, 384, 560, 767, 768, 808, 900, 1023])
    for t in range(19):
        ids = sample[n[sample] > t]
        if len(ids):
            exact(rows["warm"][ids, t], prior.choose(predict(histories[ids])), "warm proposals")
        use = n > t
        if use.any():
            histories[use], cursor[use] = feedback(histories[use], cursor[use], rows["warm"][use, t],
                                                    light[use, t])
    exact(cursor, rows["origin"], "actual states after warm-up")
    high = check.close_pixels(predict(histories), rows["policy"], "training proposals")

    ids = np.repeat(sample, 5)
    lamp = light[ids, 19]
    dream = histories[ids]
    commands = rows["branches"][sample].reshape(-1, 4)
    for j, a in enumerate(commands.T):
        if j:
            exact(prior.choose(predict(dream)), a, "imagined greedy continuations")
        given = plan.push(dream, dream[:, -1], a, lamp)
        outcome = predict(given)
        opened = prior.read(outcome)
        for column, key in enumerate(("cursors", "goals")):
            exact(opened[:, column].astype(np.int8), rows[key][sample, :, j].ravel(), "imagined "+key)
        dream = plan.push(given, outcome, a, lamp)

    actual, state = histories[ids], cursor[ids]
    for t, a in enumerate(rows["actions"][sample].reshape(-1, 32).T):
        live = a >= 0
        if not live.any():
            break
        if t:
            exact(prior.choose(predict(actual[live])), a[live], "actual greedy continuations")
        actual[live], state[live] = feedback(actual[live], state[live], a[live], light[ids[live], 19+t])
    print("CPU forecasts", calls, "proposals checked", COUNT, "max gray-level difference", high, flush=True)


def diagnostics(rows, x, reward, weights, train=TRAIN):
    """Score all five recorded returns before considering which proposal each policy prefers."""
    values = predict_values(x, weights)
    sums = check.read(rows["policy"])
    learned = rank(values, rows["policy"])
    rule = np.array([plan.select("four", sums[i], rows["branches"][i], rows["cursors"][i],
                                 rows["goals"][i], *state[:2]) for i, state in enumerate(rows["origin"])])
    greedy = sums.argmax(1)
    difference = center(reward)
    result = dict(seed=47701, train=train, dev=len(x)-train, gamma=.95,
                  names=["success", "miss", "unclear", "stay", "revisit", "new", "on_target"],
                  weights=weights.reshape(4, 7).tolist())
    for key, indices in (("train_stats", np.arange(train)), ("dev_stats", np.arange(train, len(x)))):
        y = reward[indices]
        these = difference[indices]
        row = dict(all=float(y.mean()), best=float(y.max(1).mean()), clicks=int((y > 0).sum()),
                   successes=int((y > 0).any(1).sum()), baseline_mse=float(np.square(these).mean()),
                   mse=float(np.square(these-values[indices]).mean()))
        for label, action in (("rule", rule), ("learned", learned), ("greedy", greedy)):
            row[label] = float(reward[indices, action[indices]].mean())
        result[key] = row
    return result


def compare(actual, reference):
    require(set(actual) == set(reference), "Unexpected critic report fields")
    for k, v in reference.items():
        if isinstance(v, dict):
            compare(actual[k], v)
        elif isinstance(v, float):
            require(abs(actual[k]-v) < 1e-13, "Incorrect critic metric "+k)
        else:
            require(actual[k] == v, "Incorrect critic field "+k)


@torch.inference_mode()
def verify(out, parent, vision, first):
    data, _, _, _, models = plan.checkpoint(parent, vision)
    rows = check.load(out/"training.npz")
    validate(rows)
    layouts(first, parent, rows)
    n = warmup(rows)
    reward = returns(rows["origin"], rows["actions"], rows["hit"])
    x = features(*(rows[k] for k in ("origin", "branches", "cursors", "goals")))
    exact(rows["features"], x, "all four steps of path features")
    weights = rows["weights"]
    np.testing.assert_allclose(weights, fit(x, reward), atol=1e-10, rtol=1e-10,
                               err_msg="Different ridge solution on 768 training mazes")
    report = diagnostics(rows, x, reward, weights)
    compare(json.loads((out/"critic.json").read_text()), report)
    print("Matched all 5,120 simulator returns and ridge weights. Development", report["dev_stats"], flush=True)
    count = deployment(out, data["starts"], weights)
    print("Verified", count*5, "deployed scores and", count, "rankings.", flush=True)
    cpu(models, rows, n)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "parent", "vision", "first"):
        parser.add_argument("--"+key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
