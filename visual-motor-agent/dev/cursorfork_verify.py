"""Task 00448. Independently reconstruct the frozen detour trials on CPU."""
import argparse
from collections import Counter
from functools import cache
import hashlib
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import torch

import cursorblock_check as block
from cursor_check import array, move, require
from cursorblock_audit import Table, window
from cursorblock_verify import lights
from deepgrowth_scores import identical
from folio_train import initial
from ratecontrol_check import manifest, verified
from square_check import CODES

PARENT = "510ff29b36d2e7b7e6d8d40190ddc1c6c50316414fea2062d4f7d8d4e59d4c86"
ARMS = ("Ramp", "Mean")
LENGTH = 500000


def forced(board):
    """A detour is forced only with a block strictly between aligned cells."""
    c, g, b = board.astype(np.int32).T
    inside = (c-b)*(b-g) > 0
    return inside & (c//6 == g//6) & (b//6 == g//6), inside & (c % 6 == g % 6) & (b % 6 == g % 6)


def completed(data):
    """Include the last attempt only if it reached a hit or the twelve-move limit."""
    c, g, _ = data["before"].T
    hit = (data["actions"] == b"C") & (c == g)
    require(np.array_equal(hit, data["after"][:, 1] != g), "Invalid recorded target change")
    rows = np.flatnonzero(data["reset"] | np.r_[False, hit[:-1]])
    stop = np.r_[rows[1:], len(c)]-1
    require(rows[0] == 0 and (stop-rows < 12).all(), "Invalid attempt lengths")
    ok = hit[stop] | (stop-rows == 11)
    require(ok[:-1].all(), "Missing a terminal decision")
    return rows[ok], np.where(hit[stop], stop-rows+1, 0)[ok].astype(np.int16)


def recording(parent, files, arm, totals):
    with np.load(verified(parent, files, f"arms/{arm}/stream.npz"), allow_pickle=False) as src:
        data = {k: src[k] for k in ("before", "after", "actions", "reset", "proposed")}
    require(len(data["actions"]) == LENGTH, "Truncated source")
    rows, turn = completed(data)
    starts = data["before"][rows]
    h, v = forced(starts)
    change = data["actions"] != data["proposed"]
    end = rows[-1] + (int(turn[-1]) or 12)
    override = np.logical_or.reduceat(change[:end], rows)
    for name, mask in (("all", np.ones(len(rows), bool)), ("horizontal", h), ("vertical", v)):
        win = mask & (turn > 0)
        require(totals[name] == dict(attempts=int(mask.sum()), hits=int(win.sum()),
                                    hits_with_override=int((win & override).sum())),
                f"Different live outcome for {arm} {name}")
    data["starts"], data["turn"] = rows[h | v], turn[h | v]
    data["seen"] = Counter(map(tuple, starts))
    return data


def grid():
    candidates = np.asarray(list(permutations(range(36), 3)), np.int16)
    h, v = forced(candidates)
    require(h.sum() == v.sum() == 240, "Incorrect layout balance")
    return candidates[h | v]


def donors(records):
    """Use actual clicks followed by refreshes. Each cursor shares its prefixes across layouts."""
    ticks = np.empty((4, 36), np.int32)
    for j, name in enumerate(ARMS):
        d = records[name]
        c, g, b = d["before"][:-1].T
        valid = ((d["actions"][:-1] == b"C") & (c == g) &
                 (b//6 != c//6) & (b % 6 != c % 6))
        valid[:399999] = False
        for cursor in range(36):
            indices = np.flatnonzero(valid & (c == cursor))[:2]+1
            require(len(indices) == 2, "Missing history donor")
            ticks[j::2, cursor] = indices
    return ticks


def grid_lights(original):
    rng = np.random.default_rng(44801)
    spots = np.full((4*36*36*12*4, 64), 48, np.uint8)
    for step in spots:
        step[rng.permutation(64)[:48]] = 225
    bank = spots.reshape(4, 36, 36, 12, 4, 8, 8)
    c, g, _ = block.trials()[72:216].T
    bank[0, c, g] = original[72:216]
    return bank


def check_past(saved, origins, donor, cursor, records, table, signals):
    # A past consists of five four-frame clips. The sixth is the board under test.
    cache = {}
    for i, (owner, t) in enumerate(zip(donor, origins, strict=True)):
        key = owner, t
        if key not in cache:
            d = records[owner.decode()]
            require(d["before"][t, 0] == cursor[i], "The prefix ends at another cursor")
            clip = window(int(t)+1, table, d["before"], d["after"], d["reset"],
                          None, d["actions"], signals)
            cache[key] = clip[:20].astype(np.uint8)
        require(np.array_equal(saved[i], cache[key]), f"Different past at row {i}")


def inputs(path, arm, suite, records, table, signals, bank):
    d = records[arm]
    if suite == "grid":
        starts = np.tile(grid(), (4, 1))
        c, g, _ = starts.T
        rep = np.repeat(np.arange(4, dtype=np.int16), 480)
        origin = donors(records)[rep, c]
        donor = np.asarray(ARMS, "S4")[rep % 2]
        fresh = np.zeros(len(starts), bool)
        actual = np.full(len(starts), -1, np.int16)
        feedback = bank[rep, c, g]
    else:
        origin = d["starts"].astype(np.int32)
        starts = d["before"][origin].astype(np.int16)
        rep = np.full(len(origin), -1, np.int16)
        donor = np.full(len(origin), arm.encode(), "S4")
        fresh = d["reset"][origin]
        actual = d["turn"]
        feedback = signals[origin[:, None]+np.arange(12)]
    n = len(starts)
    index = {tuple(board): i for i, board in enumerate(block.trials())}
    test = np.array([index.get(tuple(board), -1) for board in starts], np.int16)
    seen = np.array([d["seen"][tuple(board)] for board in starts], np.int32)
    require(np.array_equal(test >= 0, seen == 0), "Seen and reserved sets disagree")
    expected = dict(starts=starts, lights=feedback, rep=rep, donor=donor, origin=origin,
                    fresh=fresh, actual=actual, reserved=test >= 0, seen=seen, test=test)
    with np.load(path, allow_pickle=False) as raw:
        require(set(raw.files) == {*expected, "past"}, "Unexpected trial inputs")
        for key, x in expected.items():
            np.testing.assert_array_equal(raw[key], x, strict=True, err_msg=key)
        past = array(raw["past"], (n, 20, 64, 64), np.uint8, "past")
    check_past(past, origin, donor, starts[:, 0], records, table, signals)
    return dict(past=past, **expected)


@cache
def faded(turns):
    """Index sums by visit bitmask. Python's scalar sum preserves the live rounding rule."""
    return np.array([sum(2.**((j-turns)/4) for j in range(turns+1) if mask & (1 << j))
                     for mask in range(1 << (turns+1))])


def penalties(path, decisions):
    """Recompute successor visits from the complete path of the current attempt."""
    turns = decisions.shape[1]
    result = np.zeros((len(path), 5), np.float64)
    for i in range(turns):
        matching = path[:, i] == path[:, -1]
        if not matching.any():
            continue
        rows = np.flatnonzero(matching)
        where = path[rows]
        mask = (where == where[:, i+1:i+2]) @ (1 << np.arange(turns+1))
        count = faded(turns)[mask]
        for k, key in enumerate(CODES):
            take = decisions[rows, i] == key
            result[rows[take], k] = count[take]
    return result


def choose(scores):
    best = scores.max(axis=1, keepdims=True)
    tie = (scores == best).sum(axis=1) != 1
    return np.where(tie, b"?", CODES[scores.argmax(axis=1)])


def paired(left, right, shared):
    """Equal histories must produce equal raw forecast scores through the divergence turn."""
    same = shared.copy()
    for t in range(12):
        np.testing.assert_array_equal(left["brightness"][same, t], right["brightness"][same, t],
                                      strict=True, err_msg="Different scores before divergence")
        same &= left["actions"][:, t] == right["actions"][:, t]


def play(trials, brightness, images, carry, visits, samples):
    """Rebuild every action, including ties, before rolling history and computing any next penalty."""
    starts = trials["starts"]
    n = len(starts)
    array(brightness, (n, 12, 5), np.float64, "command scores")
    require(brightness.min() >= 0 and brightness.max() <= 1, "Invalid command scores")
    hit = np.zeros(n, np.int16)
    boards = np.full((n, 13, 3), -1, np.int16)
    boards[:, 0] = starts
    proposed, actions = np.zeros((2, n, 12), "S1")
    familiarity = np.zeros_like(brightness)
    history = np.repeat(block.render(images, starts)[:, None], 24, axis=1)
    if carry:
        history[:, :20] = trials["past"]
    digest = hashlib.sha256()
    for t in range(12):
        active = np.flatnonzero(hit == 0)
        if not len(active):
            break
        digest.update(history[active])
        raw = brightness[active, t]
        if t in (0, 4, 8, 11):
            for row in np.unique(np.linspace(0, len(active)-1, 4, dtype=int)):
                samples.append((history[active[row]].copy(), raw[row].copy()))
        counts = penalties(boards[active, :t+1, 0], actions[active, :t])
        familiarity[active, t] = counts
        proposed[active, t] = choose(raw)
        act = actions[active, t] = choose(raw-.18*counts if visits else raw)
        c, g, b = boards[active, t].T
        destination = move(c, act)
        boards[active, t+1] = boards[active, t]
        boards[active, t+1, 0] = np.where(destination == b, c, destination)
        hit[active[(act == b"C") & (c == g)]] = t+1
        if t == 11:
            break
        continuing = np.flatnonzero(hit == 0)
        history[continuing, :16] = history[continuing, 8:]
        history[continuing, 16:20] = history[continuing, 20:]
        for code, x in zip(CODES, range(8, 49, 10), strict=True):
            rows = continuing[actions[continuing, t] == code]
            history[rows, 16:20, 4:12, x:x+8] = trials["lights"][rows, t]
        history[continuing, 20:] = block.render(images, boards[continuing, t+1])[:, None]
    require(not brightness[actions == b""].any(), "Nonzero unused command scores")
    return dict(hit=hit, boards=boards, proposed=proposed, actions=actions,
                familiarity=familiarity, history_sha256=np.array(digest.hexdigest()))


@torch.inference_mode()
def forecasts(vision, path, samples):
    """A second implementation of command readout, with CPU inference and float64 means."""
    codec, net = initial(vision, "cpu")
    weights = np.load(path, allow_pickle=False)
    torch.nn.utils.vector_to_parameters(torch.from_numpy(weights.copy()), net.parameters())
    require(all(not m.training and not any(p.requires_grad for p in m.parameters())
                for m in (codec, net)), "Mutable evaluation model")
    maximum = 0.
    for start in range(0, len(samples), 16):
        rows, expected = zip(*samples[start:start+16], strict=True)
        h = codec.codes(torch.from_numpy(np.stack(rows)).float())
        frames = codec.paint(h[:, -1:] + net.ahead_block(h))[:, :4].numpy()
        values = [frames[:, :, 4:12, x:x+8].mean((1, 2, 3), dtype=np.float64)
                  for x in range(8, 49, 10)]
        actual = np.stack(values, axis=1)
        error = np.abs(actual-np.asarray(expected)).max()
        # Floating-point effects across CPU and GPU must stay below half an 8-bit level.
        require(error < .5/255, f"Sampled CPU score mismatch {error}")
        require(np.array_equal(choose(actual), choose(np.asarray(expected))), "CPU proposal mismatch")
        maximum = max(maximum, error)
    np.testing.assert_array_equal(torch.nn.utils.parameters_to_vector(net.parameters()).numpy(),
                                  weights, strict=True)
    print(len(samples), "CPU forecast samples. Maximum absolute brightness difference", maximum,
          flush=True)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def verify(out, parent, vision):
    files = manifest(parent, PARENT)
    totals = json.loads(verified(parent, files, "live-routes.json").read_text())
    records = {arm: recording(parent, files, arm, totals[arm]) for arm in ARMS}
    table, signals = Table(), lights(LENGTH)
    original = block.lights()
    bank = grid_lights(original)
    for arm in ARMS:
        baseline = load(out/arm/"classic.npz")
        src = verified(parent, files, f"arms/{arm}/forecasts/block_{LENGTH}.npz")
        identical(load(src), baseline)
        block.recount_blocks(baseline, table.images, original)
        print(arm, "matched all 360 original games and recorded live outcomes.", flush=True)
        samples = []
        for suite in ("grid", "live"):
            folder = out/arm/suite
            trials = inputs(folder/"inputs.npz", arm, suite, records, table, signals, bank)
            print(arm, suite, "reconstructed", len(trials["starts"]), "histories and lights.", flush=True)
            runs = {}
            for context in ("reset", "carry"):
                for visit in ("off", "on"):
                    recorded = load(folder/f"{context}_{visit}.npz")
                    scores = recorded.pop("brightness")
                    actual = play(trials, scores, table.images, context == "carry", visit == "on", samples)
                    identical(actual, recorded)
                    runs[context, visit] = dict(actions=actual["actions"], brightness=scores)
                    print(arm, suite, context, visit, "verified decisions",
                          int((actual["actions"] != b"").sum()), "wins", int((actual["hit"] > 0).sum()),
                          flush=True)
                paired(runs[context, "off"], runs[context, "on"], np.ones(len(trials["starts"]), bool))
            for visit in ("off", "on"):
                paired(runs["reset", visit], runs["carry", visit], trials["fresh"])
        weights = verified(parent, files, f"arms/{arm}/weights/{LENGTH}.npy")
        forecasts(vision, weights, samples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    verify(**vars(parser.parse_args()))
