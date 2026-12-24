"""Task 00435. Recount frozen trials and separate predicted from executed live behavior."""
import argparse
import json
from pathlib import Path

import numpy as np

import cursor_check as cursor
from cursor_check import array, require
from deepgrowth_scores import identical
from folio_eval import archive
from ratecontrol_check import manifest, verified
from selfplay_scores import all_moves, CODES, COMMANDS, decode
import square_check
import square_world

SOURCE = "41705aaa1b4de7f6cb88be25a409200e01f606edda8f1a3ce274fe36e1c8d6f3"
ARMS = ("Normal", "Frozen", "Slow", "Mask", "Hold", "Skip", "Try", "Rest", "Both", "Stuck", "Escape")
TICKS = (50000, 54000, 54273, 54274, 54275, 54276, 54277, 54278, 54280, 54284, 54300, 55000, 56000)
START, END = TICKS[0], TICKS[-1]
PATH = ("before", "after", "reset", "actions")


def events(data, prefix):
    """Process the whole current episode even when a measurement starts partway through."""
    n = len(data["actions"])
    full = {k: np.concatenate((prefix[k], data[k])) for k in PATH}
    before, after = (full[k].astype(np.int16) for k in ("before", "after"))
    current, target = before.T
    commands = full["actions"]
    hit = (current == target) & (commands == b"C")
    require(np.array_equal(hit, after[:, 1] != target), "Goal transition disagrees with click")
    np.testing.assert_array_equal(cursor.move(current, commands), after[:, 0])
    here, result = (36*xy[:, 0]+xy[:, 1] for xy in (before, after))
    repeat, same_action, reversal, both, timeout = np.zeros((5, len(before)), bool)
    fresh = True
    for i, is_reset in enumerate(full["reset"]):
        require(is_reset == fresh, "Wrong episode boundary")
        if fresh:
            boards, pairs = set(), set()
            deadline, second = i+12, False
        else:
            require(here[i] == result[i-1], "Discontinuous episode")
            reversal[i] = result[i] == here[i-1] and here[i] != result[i]
        boards.add(here[i])
        repeat[i] = result[i] in boards
        # Historical repeat counts never clear on exhaustion of an inhibition list.
        pair = here[i], commands[i]
        same_action[i] = pair in pairs
        pairs.add(pair)
        both[i] = hit[i] and second
        timeout[i] = i+1 == deadline and not hit[i]
        fresh = timeout[i] or both[i]
        if hit[i]:
            deadline, second = i+13, True
    np.testing.assert_array_equal(data["repeated"], repeat[-n:], strict=True)
    return dict(hits=hit[-n:], both=both[-n:], timeouts=timeout[-n:], repeated=repeat[-n:],
                repeated_actions=same_action[-n:], reversals=reversal[-n:])


def command_loss(squares, actions, lights):
    """Error on the four command strips against the noisy executed action, even in Mask."""
    # All unselected squares (and every square on exact ties) have brightness 48.
    target = np.full(squares.shape, 48, np.uint8)
    row, column = np.nonzero(actions[:, None] == CODES[None, :5])
    target[row, :, column] = lights[row]
    residual = squares - target.astype(np.float64)/255
    np.square(residual, out=residual)
    return residual.mean((1, 2, 3, 4))


def live_summary(data, prefix, held, lights, start=START, tail=1000):
    n = len(data["actions"])
    require(0 < tail <= n, "Wrong final interval")
    before, after = (array(data[k], (n, 2), np.uint8, k).astype(np.int16) for k in ("before", "after"))
    require((before < 36).all() and (after < 36).all(), "Bad live board")
    for k in ("reset", "repeated", "update"):
        array(data[k], (n,), bool, k)
    actions, proposed = (array(data[k], (n,), "S1", k) for k in ("actions", "proposed"))
    require(np.isin(actions, CODES).all(), "Invalid command")
    patches = array(data["squares"], (n, 4, 5, 8, 8), np.float32, "live squares")
    np.testing.assert_array_equal(proposed, decode(patches), strict=True)
    errors = array(data["errors"], (n, 3), np.float32, "live MSE")
    require(np.isfinite(errors).all() and errors.min() >= 0, "Invalid recorded error")
    command = command_loss(patches, actions, lights)
    flags = events(data, prefix)
    teacher = cursor.teacher(*before.T)
    moved = (before != after).any(axis=1)
    reserved = np.zeros((36, 36), bool)
    reserved[tuple(held[:, :2].T)] = True
    pre, post = reserved[tuple(before.T)], reserved[tuple(after.T)]
    require(not pre[data["reset"]].any() and not post[flags["hits"]].any(), "Reserved start or spawn")
    flags.update(updates=data["update"], moved=moved, stalled=~moved, novel=~flags["repeated"],
                 cursor_moved=before[:, 0] != after[:, 0], target_changed=before[:, 1] != after[:, 1],
                 correct_moves=actions == teacher, correct_proposals=proposed == teacher,
                 overrides=actions != proposed, goals=flags["hits"] | flags["timeouts"],
                 episodes=flags["both"] | flags["timeouts"], held_before=pre, held_after=post)

    def first(mask):
        return start+1+int(mask.argmax()) if mask.any() else None

    def interval(lo):
        def frequencies(stream):
            return {cmd: int((stream[lo:] == cmd.encode()).sum()) for cmd in COMMANDS}

        def mean(x):
            return float(x.mean(dtype=np.float64)) if x.size else None

        states = np.concatenate((before[lo:], after[lo:]))
        unique = np.unique(states, axis=0)
        latent, pixel, board = errors[lo:].T
        return dict(start=start+lo+1, end=start+n, moves=n-lo, commands=frequencies(actions),
                    proposals=frequencies(proposed), unique_boards=len(unique),
                    distinct_boards=int(reserved[tuple(unique.T)].sum()),
                    board_mse=mean(board), moving_mse=mean(board[moved[lo:]]),
                    stalled_mse=mean(board[~moved[lo:]]), pixel_mse=mean(pixel),
                    latent_mse=mean(latent), command_mse=mean(command[lo:]),
                    **{k: int(v[lo:].sum()) for k, v in flags.items()})

    totals = interval(0)
    return dict(all=totals, last=interval(n-tail), first_error=first(actions != teacher),
                first_proposal_error=first(proposed != teacher), first_timeout=first(flags["timeouts"]),
                first_held_before=first(pre), first_held_after=first(post),
                first_override=first(flags["overrides"]), first_skipped=first(~data["update"]),
                distinct_boards=totals["distinct_boards"])


def decision(arms, arm):
    reference = "Stuck" if arm in ("Stuck", "Escape") else "Normal"
    row = arms[arm]["live"]["last"]
    extra = row["moved"] - arms[reference]["live"]["last"]["moved"]
    require(row["moves"] == arms[reference]["live"]["last"]["moves"] == 1000, "Unequal tails")
    live = row["goals"] > 0 and 5*row["hits"] >= 4*row["goals"]
    held = arms[arm]["scores"][str(END)]["held"]["hit"] >= 144
    return dict(baseline=reference, extra_moved=extra, motion_gain=extra >= 200,
                live_success=live, held_success=held, recovery=live and held)


def run(out, parent):
    files = manifest(parent, SOURCE)

    def original(name):
        return verified(parent, files, "Lit/"+name)

    # Include preceding moves in the same episode, never in the measured denominators.
    with np.load(original("Live/stream.npz"), allow_pickle=False) as f:
        begin = np.flatnonzero(f["reset"][:START+1])[-1]
        prefix = {k: f[k][begin:START].copy() for k in PATH}
        expected = {k: f[k][START:END].copy() for k in (*PATH, "squares")}
    trace = np.load(original("Live/trace.npy"), allow_pickle=False)
    archived = json.loads(original("summary.json").read_text())["arms"]["Standard"]["scores"]
    starts, _ = cursor.trials()
    cursor.check_layouts(starts)
    images, test_lights = square_check.render(), square_check.lights()
    lights = square_world.lights(END, 43402)[START:]
    controls = {("Normal", START): START, ("Frozen", END): START,
                ("Stuck", END): 100000, ("Escape", END): 100000}
    arms = {}
    for arm in ARMS:
        folder = out/"arms"/arm
        ticks = TICKS if arm == "Normal" else (END,)
        info = json.loads((folder/"info.json").read_text())
        require(info["number"] == 420 and info["arm"] == arm and info["parent"] == SOURCE
                and info["start"] == START and info["end"] == END and info["ticks"] == list(ticks),
                f"Wrong run {arm}")
        with np.load(folder/"stream.npz", allow_pickle=False) as f:
            data = dict(f)
        require(len(data["actions"]) == END-START, "Wrong live duration")
        if arm == "Normal":
            for k, value in expected.items():
                np.testing.assert_array_equal(data[k], value, strict=True, err_msg=k)
            np.testing.assert_array_equal(data["errors"][:, :2], trace[START:END, :2], strict=True)
        live = live_summary(data, prefix, starts[:180], lights)
        require(live["all"]["updates"] == info["updates"], f"Wrong update count {arm}")
        rows = {}
        for t in ticks:
            with np.load(folder/"forecasts"/f"{t}.npz", allow_pickle=False) as f:
                trial = dict(f)
            row = square_check.recount(trial, starts, images, test_lights)
            held = row["held"]
            held["correct_moves"] = all_moves(trial["boards"], trial["actions"], held)
            if (arm, t) in controls:
                source = controls[arm, t]
                with np.load(original(f"Standard/forecasts/{source}.npz"), allow_pickle=False) as f:
                    identical(dict(f), trial)
                require(row == archived[str(source)], "Wrong reference scores")
            rows[str(t)] = row
            print(arm, t, "verified first and both", held["hit"], held["second"], flush=True)
        arms[arm] = dict(scores=rows, live=live)
    for name, result in arms.items():
        result["decision"] = decision(arms, name)
        tail = result["live"]["last"]
        print(name, "last 1000 moved, hits, resolved", tail["moved"], tail["hits"], tail["goals"])
    archive(out/"summary.json", dict(number=420, arms=arms), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent"):
        parser.add_argument("--"+flag, required=True, type=Path)
    run(**vars(parser.parse_args()))
