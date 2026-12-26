"""Task 00468. Independent CPU checks for the second half of the paired training life."""
import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch

from cursor_check import array, require
import eight_verify as check
import mazecursor
import mazecursor_verify as game
import pairadapt_verify as prior
from pairedbase import initial
from paired_verify import VISION
from ratecontrol_check import exact, manifest, verified


START, END, KEEP = 500000, 1000000, 16
STEPS = END-START
SAVES = tuple(range(START, END+1, 100000))
OPTIMIZER = (START+500, END-500, END)
AUDITS = np.unique([*range(START+1, START+18), *OPTIMIZER, END-499, *SAVES[1:]])
PARENT = "0a5895326249a818e14ca9687c5cb350347c8b411bd48be268d69eb9359da63b"


def collisions(before):
    """Internal walls only, in command order. The board boundary never qualifies."""
    return np.stack([game.step(before, np.full(len(before), k))[2] for k in range(4)], axis=1)


def exposure(data):
    """Separate real internal collisions, board edges and missed clicks."""
    before, command = data["before"], data["actions"]
    result, clicked, wall = game.step(before, command)
    moved = result[:, 0] != before[:, 0]
    edge = (command < 4) & ~moved & ~wall
    repeated = wall[1:] & wall[:-1] & (command[1:] == command[:-1])
    require(data["explore"][wall].all(), "Teacher wall collision")
    require((before[wall] == data["after"][wall]).all(), "Wall outcome changed")
    forced = data.get("forced", np.zeros_like(wall))
    require(not (forced & ~wall).any(), "Forced move did not hit a wall")
    return dict(steps=len(wall), hits=int(clicked.sum()), moved=int(moved.sum()), wall=int(wall.sum()),
                forced=int(forced.sum()), random_wall=int(wall.sum()-forced.sum()),
                repeated=int(repeated.sum()), edge=int(edge.sum()), miss=int(((command == 4) & ~clicked).sum()),
                explored=int(data["explore"].sum()), layouts=int(clicked.sum()+1),
                distinct_walls=len(np.unique(np.r_[before[0, 2], data["after"][clicked, 2]])))


def draws(data, held, adjacent):
    """Recover the random choices using only the old layout generator and the audited states."""
    rng = random.Random(46801)
    actions = data["actions"]
    forced = np.zeros(len(actions), bool)
    explore = np.zeros_like(forced)
    for i, (c, g, _) in enumerate(data["before"]):
        if c == g:
            scene, _ = mazecursor.layout(rng, int(c), rng.randint(8, 20), held)
            require(tuple(data["after"][i]) == scene, "Unexpected new layout")
            continue
        if adjacent[i].any() and rng.random() < .25:
            forced[i] = explore[i] = True
            require(actions[i] == rng.choice(np.flatnonzero(adjacent[i])), "Incorrect wall draw")
        elif rng.random() < .2:
            explore[i] = True
            require(actions[i] == rng.randrange(5), "Incorrect exploration draw")
    exact(data["forced"], forced, "wall schedule")
    exact(data["explore"], explore, "exploration schedule")
    exact(data["lights"], check.lights(len(actions), 46802, 4), "command lamps")


def joined(old, new):
    """The preceding 16 movements start exactly at a reset in this particular archive."""
    require(old["hit"][-KEEP-1] and not old["hit"][-KEEP:].any(), "Unexpected vm452 ending")
    exact(old["after"][-1], new["before"][0], "continuing layout and cursor")
    return {key: np.concatenate((old[key][-KEEP:], new[key])) for key in old}


def masks(explore, hit):
    """Count forbidden frames since the start of each target in each of the two phases."""
    require(explore.shape == hit.shape and not (explore & hit).any(), "Explored on a hit")
    blocked = np.empty(len(hit)*2, bool)
    blocked[::2], blocked[1::2] = explore, hit
    total = np.r_[0, np.cumsum(blocked)]
    starts = np.arange(24, len(blocked)-8)
    valid = np.stack([total[starts+j] == total[starts] for j in range(1, 9)], axis=1)
    return valid.reshape(-1, 2, 8)


def window(data, i):
    """Rebuild both 24+8 windows up to and including the command at event i+17."""
    take = slice(i, i+17)
    boards = np.stack((data["before"][take], data["after"][take]), axis=1).reshape(-1, 3)
    actions = np.repeat(data["actions"][take], 2)
    lights = np.repeat(data["lights"][take], 2, axis=0)
    return game.render(boards[:-1], actions[:-1], lights[:-1])


def labels(data, valid):
    expected = masks(data["explore"], data["hit"])
    exact(valid, expected, "target masks")
    # The origin is four movements behind the current one. The four latest
    # outcomes are pending at the end, including any new wall attempts there.
    origins = slice(12, -4)
    exact(valid[:, 0, 0], ~data["explore"][origins], "first commands")
    exact(valid[:, 1, 0], ~data["hit"][origins], "first outcomes")
    return dict(first=valid[:, :, 0].sum(0).tolist(), frames=valid.sum((0, 2)).tolist(),
                codes=(valid.sum(-1)//4).sum(0).tolist())


def snapshot(folder, tick):
    state = check.load(folder/"optimizer"/f"{tick}.npz")
    exact(state["steps"], np.int64(tick-KEEP), "Adam clock")
    for k in ("weights", "m", "v"):
        a = array(state[k], (check.WIDTH,), np.float32, k)
        require(np.isfinite(a).all() and np.any(a), "Invalid Adam state")
    require((state["v"] >= 0).all(), "Invalid second moments")
    return state["weights"]


@torch.inference_mode()
def loss(codec, model, weights, pixels, valid):
    """Evaluate each valid prefix separately, including only complete code groups."""
    torch.nn.utils.vector_to_parameters(torch.from_numpy(weights), model.parameters())
    clips = torch.from_numpy(np.stack((pixels[:32], pixels[1:])))
    past = codec.codes(clips[:, :24])
    predicted = past[:, -1:] + model.ahead_block(past)
    images = codec.paint(predicted).double()
    terms, values = [], []
    for i, (clip, length) in enumerate(zip(clips, valid.sum(1), strict=True)):
        groups = length//4
        if groups:
            truth = codec.codes(clip[None, 24:24+groups*4])[0]
            terms.extend((predicted[i, :groups].double()-truth).square().flatten(1).mean(1).tolist())
        for j in range(length):
            error = images[i, j]-clip[j+24].double()/255
            values.extend([float(error.square().mean())]*(4 if j == 0 else 1))
    return np.array([np.mean(terms) if terms else 0., np.mean(values)])


def stream(out, parent):
    files = manifest(parent, PARENT)
    for k in ("stream.npz", "audit.npz", "weights/500000.npy", "optimizer/500000.npz"):
        verified(parent, files, "demo/"+k)
    old = check.load(parent/"demo/stream.npz")
    folder = out/"demo"
    data = check.load(folder/"stream.npz")
    array(data["forced"], (STEPS,), bool, "forced flags")
    require(len(data["actions"]) == STEPS, "Incomplete continuation")
    life = joined(old, data)
    audit = check.load(parent/"demo/audit.npz")
    require(audit["ticks"][-1] == START, "Wrong parent clock")
    exact(audit["windows"][-1, 2:], window(life, 0)[:31], "vm452 overlap")
    _, held = mazecursor.held_layouts()
    require(check.digest(np.array(sorted(held), np.int64)) == prior.HELD, "Different held mazes")
    # Include the original start of the partially seen maze. Check every move
    # against the game, every layout against the holdout and every teacher path.
    prior.events(life, held)
    print("vm452", exposure(old), flush=True)
    print("vm453", exposure(data), flush=True)
    adjacent = collisions(data["before"])
    eligible = adjacent.any(1) & ~data["hit"]
    draws(data, held, adjacent)
    valid = check.load(folder/"masks.npz")["valid"]
    counts = labels(life, valid)
    contacts = game.step(life["before"][12:-4], life["actions"][12:-4])[2]
    require(not valid[contacts, 0, 0].any() and valid[contacts, 1, 0].all(),
            "Invalid labels on wall contacts")
    print("Eligible for targeted wall attempts", int(eligible.sum()), "supervised wall results",
          int(contacts.sum()), "policy and dynamics labels", counts, flush=True)
    config = json.loads((folder/"config.json").read_text())
    expected = dict(start=START, stop=END, parent=PARENT, lr=3e-5, vision=VISION, seed=46801,
                    wall=.25, explore=.2, first=4, params=check.WIDTH, video=prior.film_hash(life))
    require(all(config[k] == v for k, v in expected.items()), "Different settings or training frames")
    return life, valid


def verify(out, parent, vision):
    life, valid = stream(out, parent)
    folder = out/"demo"
    audit = check.load(folder/"audit.npz")
    exact(audit["ticks"], AUDITS, "audited movement clocks")
    for t, pixels in zip(AUDITS, audit["windows"], strict=True):
        exact(pixels, window(life, int(t)-START-1), "33 observed frames")
    original = snapshot(parent/"demo", START)
    exact(original, np.load(parent/"demo/weights/500000.npy", allow_pickle=False), "parent weights")
    codec, model = initial(vision, "cpu")
    require(not any(p.requires_grad for p in codec.parameters()), "Unfrozen codec")
    losses = np.load(folder/"losses.npy", allow_pickle=False)
    array(losses, (STEPS, 2), np.float32, "losses")
    require(np.isfinite(losses).all() and (losses >= 0).all(), "Invalid training losses")
    errors = []
    for t in sorted(set(SAVES+OPTIMIZER)):
        if t in SAVES:
            w = np.load(folder/"weights"/f"{t}.npy", allow_pickle=False)
            array(w, (check.WIDTH,), np.float32, "predictor")
            require(np.isfinite(w).all(), "Invalid predictor weights")
        if t == START:
            exact(w, original, "resumed predictor")
        if t in OPTIMIZER:
            state = snapshot(folder, t)
            if t in SAVES:
                exact(w, state, "final predictor")
            w = state
        if t < END:
            i = t-START
            estimate = loss(codec, model, w, window(life, i), valid[i])
            errors.append(np.abs(estimate-losses[i]))
    worst = np.max(errors, axis=0)
    require((worst < .0002).all(), f"CPU loss mismatch {worst}")
    print("Verified 16 prior events, all training frames and masks,", len(AUDITS), "sampled windows,",
          len(errors), "paired CPU losses. Largest absolute differences", worst, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "parent", "vision"):
        parser.add_argument("--"+key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
