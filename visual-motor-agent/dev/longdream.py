"""Task 469. Thirty-two imagined movement pairs without simulator feedback."""
import argparse
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from correction_model import check_base
import eight
from folio_eval import archive
import longdream_scores as scores
import mazecursor as maze
from mazecursor_eval import trace
from paired import probes
from paired_eval import append, light
from pairedbase import initial
from priming_audit import require
from salience import WIDTH
from stream_live import save

TICKS = (500000, 1000000)
FIXED = ("walk", "wall")
STEPS = 32


def script(start, with_walls):
    """Minimize contacts displaced by one position from 4, 8, ..., 32.

    Some starting positions cannot reach an internal wall in exactly three
    steps. Backward dynamic programming checks the entire remaining schedule
    before accepting a movement. Neither checkpoint influences these choices.
    """
    cell, goal, mask = map(int, start)
    allowed = {}
    walls = {}
    for c, neighbors in enumerate(maze.ADJ):
        allowed[c] = [(a, v) for a, v in enumerate(neighbors) if v != c and not mask & (1 << v)]
        walls[c] = [a for a, v in enumerate(neighbors) if v != c and mask & (1 << v)]
    contacts = STEPS//4 if with_walls else 0
    impossible = STEPS+1

    def choices(c, t, hits):
        # t is the one-based index of the next decision.
        if hits < contacts:
            delay = t-4*(hits+1)
            if delay > 1:
                return
            if abs(delay) <= 1 and walls[c]:
                yield abs(delay)+cost(c, t+1, hits+1), walls[c][0], c
        for a, v in allowed[c]:
            yield cost(v, t+1, hits), a, v

    @lru_cache(maxsize=None)
    def cost(c, t, hits):
        if hits == contacts:
            return 0
        if t > STEPS:
            return impossible
        return min((price for price, _, _ in choices(c, t, hits)), default=impossible)

    require(cost(cell, 1, 0) < impossible, "No feasible sequence of wall contacts")
    visits = [0]*36
    visits[cell] = 1
    actions, previous, hits = [], None, 0
    seeking = cell != goal
    for t in range(1, STEPS+1):
        preferred = maze.teacher(cell, goal, mask) if seeking else None
        # Among minimum-shift routes, take a contact when due, otherwise favor
        # the teacher until first arrival, then avoid immediate reversal and
        # prefer less visited neighbors. UDLR order breaks remaining ties.
        def rank(choice):
            price, a, v = choice
            return price, v != cell, a != preferred, v == previous, visits[v], a

        _, action, dest = min(choices(cell, t, hits), key=rank)
        actions.append(action)
        if dest == cell:
            hits += 1
        else:
            previous, cell = cell, dest
            visits[cell] += 1
            seeking = seeking and cell != goal
    cost.cache_clear()
    require(hits == contacts, "Wrong number of scheduled contacts")
    return np.array(actions, np.int8)


def scripts():
    data = probes()
    starts = data["starts"]
    for mode in FIXED:
        data[mode] = np.stack([script(s, mode == "wall") for s in starts])
    np.testing.assert_array_equal(data["walk"][:, :8], data["teacher"], strict=True)
    require(data["lights"].shape[1] == STEPS, "Expected 32 lamp textures")
    after = trace(starts, data["wall"])[0][:, :, 0]
    stationary = np.column_stack((starts[:, 0], after[:, :-1])) == after
    data["shifted"], schedule = scores.schedule(stationary)
    return data, schedule


def rollout(starts, history, lights, predict, commands=None):
    """Fixed scripts never query the world. Free play queries it only to stop.

    predict receives a batch of 24-frame histories and returns the first raw
    image of each forecast. Its only future inputs are its own board pixels
    plus the command strip. The last real observation is at decision zero.
    """
    n, limit = lights.shape[:2]
    free = commands is None
    images = history.copy()
    inputs = hashlib.sha256()
    results = np.zeros((n, limit, 64, 64), np.uint8)
    actions = np.full((n, limit), -1, np.int8)
    rows = dict(results=results, actions=actions)
    active = np.ones(n, bool)
    if free:
        rows["policy"] = np.zeros_like(results)
        cursor = starts[:, 0].copy()
    else:
        require(commands.shape == actions.shape and ((0 <= commands) & (commands < 4)).all(),
                "Fixed scripts require directions only")
    for t in range(limit):
        ids = np.flatnonzero(active)
        if not len(ids):
            break
        past = np.ascontiguousarray(images[ids])
        if free:
            inputs.update(past)
            proposal = predict(past)
            rows["policy"][ids, t] = proposal
            a = eight.actions(proposal)
        else:
            a = commands[ids, t]
        actions[ids, t] = a
        lamps = lights[ids, t]
        issued = append(past, light(past[:, -1], a, lamps))
        inputs.update(issued)
        outcome = predict(issued)
        results[ids, t] = outcome
        images[ids] = append(issued, light(outcome, a, lamps))
        if free:
            for i, action in zip(ids, a, strict=True):
                if action == 4 and cursor[i] == starts[i, 1]:
                    active[i] = False
                else:
                    cursor[i] = maze.move(cursor[i], action, starts[i, 2])
    rows["history_sha256"] = np.array(inputs.hexdigest())
    return rows


def compare(folder):
    if not all((folder/str(t)/"summary.json").is_file() for t in TICKS):
        return
    paired = {}
    for mode in FIXED:
        first, last = [folder/str(t)/(mode+".npz") for t in TICKS]
        with np.load(first, allow_pickle=False) as earlier, np.load(last, allow_pickle=False) as later:
            paired[mode] = scores.paired(earlier, later)
    archive(folder/"paired.json", paired, False)


@torch.inference_mode()
def evaluate(out, vision, parent, tick=None):
    torch.use_deterministic_algorithms(True)
    codec, net = initial(vision, "cuda")
    require(all(not m.training and not any(p.requires_grad for p in m.parameters())
                for m in (codec, net)), "Expected frozen vision and predictor")
    original = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    root = out/"eval"
    root.mkdir(parents=True, exist_ok=True)
    data, schedule = scripts()
    save(root/"probes.npz", data)
    starts = data["starts"]

    def predict(batch):
        parts = torch.from_numpy(batch).split(64)
        return np.concatenate([eight.forecast(codec, net, part.cuda())[:, 0].cpu().numpy() for part in parts])

    for t in TICKS if tick is None else (tick,):
        folder = root/str(t)
        folder.mkdir(exist_ok=True)
        weights = np.load(parent/"demo"/"weights"/f"{t}.npy", allow_pickle=False)
        require(weights.dtype == np.float32 and weights.shape == (WIDTH,) and np.isfinite(weights).all(),
                "Invalid predictor weights")
        vector_to_parameters(torch.from_numpy(weights).cuda(), net.parameters())
        report = dict(tick=t, games=len(starts), schedule=schedule)
        for mode in (*FIXED, "free"):
            rows = rollout(starts, data["history"], data["lights"], predict, data.get(mode))
            rows.update(scores.outcomes(starts, rows["actions"], rows["results"]))
            rows["weights_sha256"] = np.array(hashlib.sha256(weights).hexdigest())
            if mode == "walk":
                require(rows["moved"].all(), "Walk must never stall")
            elif mode == "wall":
                require((rows["wall"] | rows["moved"]).all(), "Expected only wall contacts and movement")
                require(scores.schedule(rows["wall"])[1] == schedule, "Unexpected contact schedule")
            report[mode] = scores.summary(starts, rows)
            save(folder/(mode+".npz"), rows)
            print(t, mode, "prefixes", [report[mode]["horizon"][str(h)]["prefix"] for h in scores.HORIZONS],
                  "clicks", report[mode]["totals"]["clicks"], flush=True)
        check_base(codec, original)
        np.testing.assert_array_equal(parameters_to_vector(net.parameters()).cpu().numpy(), weights, strict=True)
        archive(folder/"summary.json", report, False)
    compare(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "vision", "parent"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--tick", type=int, choices=TICKS)
    evaluate(**vars(parser.parse_args()))
