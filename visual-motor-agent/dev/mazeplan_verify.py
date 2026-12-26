"""Tasks 00474–00477. Independent CPU audit of action selection and maze outcomes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cursor_check import array, require
import eight_verify as check
import mazecursor_verify as game
import paired_verify as prior
from pairedbase import initial
from ratecontrol_check import exact, manifest, verified


PARENT = "a5804f629ce68a73e82b31d500d92f24fa3caea590ab23fe9660d06529640d9d"
VISION = "e247aa9ca04beeeef79db7a3e8a5d323c18d35e25397efb769c8310a83223789"
ARMS = {459: ["greedy", "veto"], 460: ["veto", "five"], 461: ["five", "four", "eight"],
        462: ["four", "value"]}
HORIZON = dict(greedy=1, veto=1, five=1, four=4, eight=8, value=4)
N, LIMIT = 288, 32


def checkpoint(parent, vision):
    """Check the frozen weights, prior held layouts and archived greedy rollout."""
    hashes = manifest(parent, PARENT)
    verified(parent, hashes, "eval/probes.npz")
    data, distances, lengths = prior.probes(parent/"eval")
    verified(vision, manifest(vision, VISION), "vision_20000.pt")
    codec, model = initial(vision, "cpu")
    require(all(not m.training and not any(p.requires_grad for p in m.parameters())
                for m in (codec, model)), "Expected frozen CPU models")
    vector = verified(parent, hashes, "demo/weights/1000000.npy")
    weights = np.load(vector, allow_pickle=False)
    array(weights, (check.WIDTH,), np.float32, "predictor")
    require(np.isfinite(weights).all(), "Nonfinite predictor")
    old = verified(parent, hashes, "eval/1000000/predictions.npz")
    with np.load(old, allow_pickle=False) as z:
        require(z["weights_sha256"].item() == check.digest(weights), "Wrong vm453 predictor")
    return data, distances, lengths, old, (codec, model, weights)


def layout(arm, rows, n=N, limit=LIMIT):
    dims = (n, limit)
    for key in ("policy", "results"):
        array(rows[key], (*dims, 64, 64), np.uint8, key)
    for key in ("branches", "cursors", "goals"):
        array(rows[key], (*dims, 5, HORIZON[arm]), np.int8, key)
    if arm == "value":
        values = array(rows["values"], (*dims, 5), np.float32, "branch values")
        require(np.isfinite(values).all() and not values[rows["actions"] < 0].any(), "Invalid values")
    array(rows["actions"], dims, np.int8, "executed commands")
    array(rows["after"], (*dims, 3), np.int64, "actual outcomes")
    array(rows["hit"], (n,), np.int16, "terminal times")


def move(boards, command):
    """Test explicit border cells and wall bits independently of the rollout code."""
    require(((command >= 0) & (command <= 4)).all(), "Missing or invalid command")
    cell, goal, mask = boards.T
    edge = ((command == 0) & (cell < 6)) | ((command == 1) & (cell >= 30))
    edge |= ((command == 2) & (cell % 6 == 0)) | ((command == 3) & (cell % 6 == 5))
    candidate = cell+np.where(edge, 0, np.array([-6, 6, -1, 1, 0])[command])
    contact = ((mask >> candidate) & 1) != 0
    result = boards.copy()
    result[:, 0] = np.where(contact, cell, candidate)
    return result, (command == 4) & (cell == goal), contact


def simulator(starts, actions):
    """Replay the 6×6 simulator stopping on a successful click, including on the last step."""
    n, limit = actions.shape
    state = starts.copy()
    after = np.full((n, limit, 3), -1, np.int64)
    hit = np.zeros(n, np.int16)
    wall = np.zeros_like(actions, bool)
    for t, step in enumerate(actions.T):
        active = hit == 0
        require((step[~active] == -1).all(), "Command after successful click")
        nxt, done, wall[active, t] = move(state[active], step[active])
        state[active] = after[active, t] = nxt
        hit[np.flatnonzero(active)[done]] = t+1
    return after, hit, wall


def progress(actions, cursors, goals, c, g):
    """Walk one dream. Only the board immediately before a click can establish success."""
    stalls = unknown = 0
    for i, (a, new, target) in enumerate(zip(actions, cursors, goals, strict=True)):
        if a == 4:
            if c >= 0 and c == g:
                return i+1, stalls, unknown
            stalls += 1
        elif min(new, c) < 0:
            unknown += 1
        elif new == c:
            stalls += 1
        c, g = new, target
    return len(actions)+1, stalls, unknown


def select(arm, sums, paths, cursors, goals, c, g, values=None):
    """Choose from the saved dreams before consulting any simulated outcomes."""
    order = sorted(range(5), key=lambda a: -int(sums[a]))
    first = order[0]
    if arm == "greedy":
        return first
    if arm == "veto":
        return order[1] if first < 4 and c >= 0 and cursors[first, 0] == c else first
    if arm == "value":
        return max(order, key=lambda a: values[a])
    return min(order, key=lambda a: progress(paths[a], cursors[a], goals[a], c, g))


def uses(arm, greedy, actions):
    slots = np.arange(5)
    occupied = actions[..., None] >= 0
    if arm == "greedy":
        return occupied & (slots == greedy[..., None])
    if arm == "veto":
        return occupied & ((slots == greedy[..., None]) | (slots == actions[..., None]))
    return np.broadcast_to(occupied, (*actions.shape, 5))


def choices(arm, rows, before):
    """Check all command rankings, including rejected proposals and unused branch slots."""
    actions = rows["actions"]
    active = actions >= 0
    sums = check.read(rows["policy"])
    greedy = sums.argmax(-1).astype(np.int8)
    used = uses(arm, greedy, actions)
    paths, cursors, goals = (rows[k] for k in ("branches", "cursors", "goals"))
    require((paths[~used] == -1).all() and (cursors[~used] == -9).all()
            and (goals[~used] == -9).all(), "Unexpected unused branch")
    require(((paths[used] >= 0) & (paths[used] < 5)).all(), "Invalid imagined command")
    require(np.array_equal(paths[used][:, 0], np.nonzero(used)[2]), "Wrong initial intervention")
    for x in (cursors, goals):
        require(((x[used] >= -3) & (x[used] < 36)).all(), "Invalid imagined cell")
    expected = np.full_like(actions, -1)
    for i, j in zip(*np.nonzero(active), strict=True):
        v = rows["values"][i, j] if arm == "value" else None
        expected[i, j] = select(arm, sums[i, j], paths[i, j], cursors[i, j], goals[i, j],
                                *before[i, j, :2], v)
    exact(actions, expected, arm+" decisions")
    return sums, greedy, used


def audit_results(rows):
    active = rows["actions"] >= 0
    chosen = rows["actions"][active]
    result = rows["results"]
    require(not result[~active].any() and not rows["policy"][~active].any(), "Prediction after click")
    decoded = np.full_like(rows["after"], -1)
    decoded[active] = prior.read(result[active])
    for j, key in enumerate(("cursors", "goals")):
        forecast = rows[key][active][np.arange(len(chosen)), chosen, 0]
        exact(decoded[active][:, j].astype(np.int8), forecast, key+" at first step of selected path")
    return decoded


def baseline(arm, rows, used, old):
    """Every maze has the same real first input across policies and all five vm453 interventions."""
    with np.load(old, allow_pickle=False) as z:
        exact(rows["policy"][:, 0], z["policy"][:, 0], "vm453 initial policy")
        first = z["inserted"][:, :, 0]
        cells = prior.read(first)
        selected = used[:, 0]
        for j, field in enumerate(("cursors", "goals")):
            exact(rows[field][:, 0, :, 0][selected], cells[..., j][selected].astype(np.int8),
                  "vm453 opening "+field)
        executed = first[np.arange(len(first)), rows["actions"][:, 0]]
        check.close_pixels(executed, rows["results"][:, 0], "vm453 first outcomes")
        if arm == "greedy":
            for k in ("actions", "after", "hit"):
                exact(rows[k], z[k], "vm453 "+k)
            exact(rows["policy"], z["live_policy"], "vm453 policies")
            check.close_pixels(rows["results"], z["live"], "vm453 live results")


def summary(rows, before, decoded, wall, greedy, used, distance, lengths):
    """Assess the real and proposed commands only after checking decisions on the dream traces."""
    after, hit, actions = (rows[k] for k in ("after", "hit", "actions"))
    n, steps = actions.shape
    horizon = rows["branches"].shape[-1]
    active = actions >= 0
    i, j = np.nonzero(active)
    terminal = np.arange(1, steps+1) == hit[:, None]
    moved = active & (before[..., 0] != after[..., 0])
    optimal = distance[i, before[i, j, 0]] > distance[i, after[i, j, 0]]
    mistakes = active & (actions == 4) & ~terminal
    edge = active & (actions < 4) & ~moved & ~wall
    repeated = (actions[:, 1:] == actions[:, :-1]) & wall[:, :-1]
    alternative, clicked, _ = move(before[active], greedy[active])
    legal = alternative[:, 0] != before[i, j, 0]
    changed = actions[active] != greedy[active]
    accepted = moved[active] | terminal[active]
    chosen = i, j, actions[active]
    path, cursors, goals = (rows[k][chosen] for k in ("branches", "cursors", "goals"))
    previous = np.column_stack((before[i, j, 0], cursors[:, :-1]))
    target = np.column_stack((before[i, j, 1], goals[:, :-1]))
    forecast = ((path == 4) & (previous == target) & (previous >= 0)).any(-1)
    until = hit[i]-j
    realized = (until >= 1) & (until <= horizon)
    scored = active & ~terminal
    right = (decoded[scored] == after[scored]).all(-1)
    flags = dict(solved=hit > 0, shortest=hit == lengths+1)
    count = lambda x: int(np.count_nonzero(x))
    totals = dict(solved=count(flags["solved"]), shortest=count(flags["shortest"]),
                  decisions=len(i), optimal=count(optimal)+count(terminal), wall=count(wall),
                  edge=count(edge), miss=count(mistakes), repeats=count(repeated), overrides=count(changed),
                  legal_rejected=count(changed & legal), click_rejected=count(changed & clicked),
                  rescued=count(accepted & ~(legal | clicked)), spoiled=count(~accepted & (legal | clicked)),
                  exact=count(right), scored=len(right), forecasts=len(i)+count(used)*(2*horizon-1),
                  predicted_clicks=count(forecast), realized_clicks=count(forecast & realized),
                  timed_out_stuck=count((hit == 0) & wall[:, -16:].all(1)))
    if used[active].all():
        correct = np.column_stack([move(before[:, 0], np.full(n, a))[0][:, 0] for a in range(5)])
        totals["first_centers"] = count(rows["cursors"][:, 0, :, 0] == correct)
    return totals, flags


def paired(first, later):
    return {k: dict(gained=int((value & ~first[k]).sum()), lost=int((first[k] & ~value).sum()))
            for k, value in later.items()}


def sample_ids(rows, greedy):
    """Sample from each distance band, changes of plan and the latest decisions actually taken."""
    executed = rows["actions"]
    active = executed >= 0
    ids = {(i, t) for i in (0, 96, 192) for t in (0, 5)}
    for subset in (active & (executed != greedy), active & (executed == 4)):
        choices = np.argwhere(subset)
        if len(choices):
            ids.update(map(tuple, choices[[0, len(choices)//2, -1]]))
    longest = int(active.sum(1).argmax())
    ids.add((longest, int(active[longest].sum()-1)))
    return np.array(sorted(ids)).T


def histories(data, actions, before, after, indices, ticks):
    """Reconstruct real pairs immediately preceding each sampled decision."""
    samples = []
    for index, tick in zip(indices, ticks, strict=True):
        begin = max(0, tick-12)
        span = slice(begin, tick)
        commands = actions[index, span]
        if len(commands):
            states = np.stack((before[index, span], after[index, span]), axis=1)
            actual = game.render(states.reshape(-1, 3), np.repeat(commands, 2),
                                 np.repeat(data["lights"][index, span], 2, axis=0))
            frames = np.concatenate((data["history"][index], actual))
        else:
            frames = data["history"][index]
        samples.append(frames[-24:])
    return np.stack(samples)


def push(inputs, boards, actions, lamps):
    """Keep the raw 48 board rows, replacing only the lamp strip with the current texture."""
    out = np.empty_like(inputs)
    out[:, :-1] = inputs[:, 1:]
    out[:, -1, 16:] = boards[:, 16:]
    out[:, -1, :16] = 22
    for a in range(5):
        x = 8+10*a
        out[:, -1, 4:12, x:x+8] = 48
        out[actions == a, -1, 4:12, x:x+8] = lamps[actions == a]
    return out


def cpu(models, data, rows, before, greedy, used):
    """Independently reforecast proposals, rejected actions and later greedy dream commands."""
    def predict(history):
        return np.concatenate([check.predict(*models, history[k:k+16])[0][:, 0]
                               for k in range(0, len(history), 16)])

    i, t = sample_ids(rows, greedy)
    history = histories(data, rows["actions"], before, rows["after"], i, t)
    high = check.close_pixels(predict(history), rows["policy"][i, t], "real proposals")
    branch, first = np.nonzero(used[i, t])
    path = i[branch], t[branch], first
    chosen = rows["actions"][path[:2]] == first
    lamps = data["lights"][path[:2]]
    inputs = history[branch]
    commands = rows["branches"][path]
    for k, action in enumerate(commands.T):
        if k:
            exact(prior.choose(predict(inputs)), action, f"dream proposal {k+1}")
        issued = push(inputs, inputs[:, -1], action, lamps)
        result = predict(issued)
        if k == 0:
            selected = rows["results"][path[:2]][chosen]
            high = max(high, check.close_pixels(result[chosen], selected, "selected forecasts"))
        cells = prior.read(result)
        for slot, name in enumerate(("cursors", "goals")):
            exact(cells[:, slot].astype(np.int8), rows[name][path][:, k], f"dream {name} {k+1}")
        inputs = push(issued, result, action, lamps)
    return len(i)+len(branch)*(2*commands.shape[-1]-1), high


def review(arm, rows, data, d, lengths, old, models):
    layout(arm, rows)
    after, hit, wall = simulator(data["starts"], rows["actions"])
    exact(rows["after"], after, arm+" outcomes")
    exact(rows["hit"], hit, arm+" terminal times")
    before = np.column_stack((data["starts"][:, None], after[:, :-1]))
    _, greedy, used = choices(arm, rows, before)
    decoded = audit_results(rows)
    baseline(arm, rows, used, old)
    forecasts, largest = cpu(models, data, rows, before, greedy, used)
    totals, flags = summary(rows, before, decoded, wall, greedy, used, d, lengths)
    print(arm, "solves", totals["solved"], "shortest", totals["shortest"], "forecasts",
          totals["forecasts"], "CPU sample", forecasts, "max saved pixel difference", largest, flush=True)
    return totals, flags


@torch.inference_mode()
def verify(out, parent, vision):
    recorded = json.loads((out/"summary.json").read_text())
    experiment = recorded["experiment"]
    require(experiment in ARMS and recorded["arms"] == ARMS[experiment], "Unexpected arm order")
    inputs = checkpoint(parent, vision)
    scores, comparisons = {}, {}
    for j, arm in enumerate(ARMS[experiment]):
        rows = check.load(out/(arm+".npz"))
        scores[arm], flags = review(arm, rows, *inputs)
        if not j:
            first = flags
        else:
            comparisons[arm] = paired(first, flags)
    require(recorded["scores"] == scores, "Incorrect per-arm scores")
    require(recorded["paired"] == comparisons, "Incorrect gains or losses")
    print("Verified all simulated episodes, command rankings and paired scores.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "parent", "vision"):
        parser.add_argument("--"+key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
