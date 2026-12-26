"""Task 00465. Independent CPU replay of command/result pairs and frozen vision reads."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from boardvision_verify import cells
from cursor_check import array, require
import eight_verify as check
from manyblocks_verify import classify
import mazecursor
import mazecursor_verify as maze
from ratecontrol_check import exact
from twopass_eval import load_checkpoint


# Decoded directly from the final 13 boards and 12 brightness choices in vm448 probes.npz.
PRIOR_STATES = "f3a501ad9a5a57f7726050d6dfe76f3a2fd99d1877a936275125a2badfaab6b9"
PRIOR_COMMANDS = "f89b61e65e1da829fe930ce4b56b69e4238600b1db13449168cfae3893dffd3a"
N = 288


def images(states, actions, lights):
    """Make interleaved before/after pictures with exactly the same lamp texture."""
    shape = actions.shape
    require(states.shape == (*shape[:-1], shape[-1]+1, 3), "Expected one more board than actions")
    boards = np.stack((states[..., :-1, :], states[..., 1:, :]), axis=-2)
    pixels = maze.render(boards.reshape(-1, 3), np.repeat(actions.ravel(), 2),
                         np.repeat(lights.reshape(-1, 8, 8), 2, axis=0))
    return pixels.reshape(*shape[:-1], shape[-1]*2, 64, 64)


def reference():
    """Recover the original histories, then independently replay all prior commands."""
    cases, _ = mazecursor.held_layouts()
    prior = [case[2][-13:] for case in cases]
    states = np.array([[p for p, a in row] for row in prior], np.int64)
    actions = np.array([[a for p, a in row[1:]] for row in prior], np.int8)
    require(check.digest(states) == PRIOR_STATES and check.digest(actions) == PRIOR_COMMANDS,
            "Different vm448 inputs")
    before, after = (x.reshape(-1, 3) for x in (states[:, :-1], states[:, 1:]))
    d = maze.distances(before)
    exact(maze.teacher(before, d, np.arange(len(before))), actions.ravel(), "lead-in commands")
    actual, hits, _ = maze.step(before, actions.ravel())
    exact(actual[:, 0], after[:, 0], "lead-in cursor")
    exact(actual[~hits], after[~hits], "lead-in outcomes")
    require(hits.reshape(N, 12)[:, -1].all() and (after[hits, 2] != before[hits, 2]).all(),
            "Last command must reveal a different maze")
    starts = states[:, -1].copy()
    maze.lengths(starts)
    lamps = check.lights(N*44, 46501, 4).reshape(N, 44, 8, 8)
    history = images(states, actions, lamps[:, :12])
    return starts, history, lamps[:, 12:]


def outcomes(starts, lamps):
    """Try UDLRC once, repeat each choice and then resume the shortest-path teacher."""
    n = len(starts)
    d = maze.distances(starts)
    rows = np.repeat(np.arange(n), 5)
    states = np.empty((n*5, 6, 3), np.int64)
    commands = np.empty((n*5, 5), np.int8)
    states[:, 0] = starts[rows]
    for j in range(5):
        before = states[:, j]
        commands[:, j] = np.tile(np.arange(5), n) if j < 2 else maze.teacher(before, d, rows)
        result, hit, _ = maze.step(before, commands[:, j])
        require(not hit.any(), "Maze too short for inserted commands")
        states[:, j+1] = result
    frames = images(states, commands, lamps[rows, :5]).reshape(n, 5, 10, 64, 64)
    return frames[:, :, :8], frames[:, :, 8], states.reshape(n, 5, 6, 3)


def labels(frames):
    """Give tied, missing and duplicate objects no credit for an exact board."""
    rows = frames.reshape(-1, 1, 64, 64)
    return classify(cells(rows)).reshape(*frames.shape[:-2], 36)


def readings(truth, decoded):
    array(decoded, truth.shape, np.uint8, "reconstructions")
    commands = check.read(truth).argmax(-1) == check.read(decoded).argmax(-1)
    expected = labels(truth)
    require((expected < 5).all(), "Ambiguous reference board")
    boards = (expected == labels(decoded)).all(-1)
    good = commands & boards
    counts = dict(command=int(commands.sum()), board=int(boards.sum()), clip=int(good.all(-1).sum()))
    if good.ndim == 3:
        both = good[..., :2].all(-1)
        counts.update(first=int(both.sum()), all_five=int(both.all(-1).sum()))
        counts.update(by_command=both.sum(0).tolist(), command_frame=int(good[..., 0].sum()),
                      result_frame=int(good[..., 1].sum()), repeat=int(good[..., 2:4].all(-1).sum()))
        moved = (truth[..., 0, 16:, :] != truth[..., 1, 16:, :]).any(axis=(-1, -2))
        click = check.read(truth[..., 0, :, :]).argmax(-1) == 4
        require(not (click & moved).any(), "Early click changed the target")
        for name, mask in (("moved", moved), ("blocked", ~click & ~moved), ("miss", click)):
            counts[name] = [int(both[mask].sum()), int(mask.sum())]
    return counts, commands, boards


def issues(truth, decoded):
    """Count missing, duplicate and misplaced cursors separately from tile ties."""
    expected = maze.decode(truth.reshape(-1, 8, 64, 64))
    actual = maze.decode(decoded.reshape(-1, 8, 64, 64))
    c = actual[..., 0]
    return dict(missing=int((c == -1).sum()), duplicate=int((c == -2).sum()),
                tied=int((c == -3).sum()), misplaced=int(((c >= 0) & (c != expected[..., 0])).sum()),
                goal_errors=int((actual[..., 1] != expected[..., 1]).sum()),
                wall_errors=int((actual[..., 2] != expected[..., 2]).sum()))


def passed(summary, games):
    return all(100*summary[key]["first"] >= 99*games*5 for key in ("aligned", "shifted"))


def aligned_input(history, raw, tail, shifted):
    """Keep the same frame identities while shifting codec group boundaries by one."""
    if not shifted:
        return raw, slice(None)
    previous = np.repeat(history[:, None, -3:], raw.shape[1], axis=1)
    return np.concatenate((previous, raw, tail[:, :, None]), axis=2), slice(3, 11)


@torch.inference_mode()
def cpu(model, inputs, keep, expected):
    """Use full four-frame groups on a subset from each distance band."""
    selected = np.arange(0, len(inputs), 12)
    n = inputs.shape[-3]
    x = np.ascontiguousarray(inputs[selected]).reshape(-1, n, 64, 64)
    samples = []
    for batch in torch.from_numpy(x).split(16):
        result = model.paint(model.codes(batch))
        require(torch.isfinite(result).all(), "Nonfinite CPU reconstruction")
        samples.append((result[:, keep]*255).round().clamp(0, 255).byte().numpy())
    recovered = np.concatenate(samples).reshape(expected[selected].shape)
    return check.close_pixels(recovered, expected[selected], "paired vision")


def verify(out, vision):
    with (vision/"Moving/vision_40000.pt").open("rb") as file:
        require(hashlib.file_digest(file, "sha256").hexdigest() == check.VISION, "Different codec")
    model = load_checkpoint(vision/"Moving", "Moving", 40000, "cpu")
    z = check.load(out/"vision.npz")
    starts, history, lamps = reference()
    raw, tail, states = outcomes(starts, lamps)
    for name, data in (("starts", starts), ("history", history), ("raw", raw), ("tail", tail)):
        exact(z[name], data, name)
    exact(maze.decode(raw[:, :, 1::2].reshape(-1, 4, 64, 64)).reshape(N, 5, 4, 3),
          states[:, :, 1:5], "actual branch outcomes")
    summary = dict(vision=check.VISION)
    counts, cmd, board = readings(history, z["history_read"])
    summary["history"] = counts
    clicks = check.read(history[:, ::2]).argmax(-1) == 4
    correct = (cmd & board).reshape(N, 12, 2).all(-1)
    delta = cpu(model, history, slice(None), z["history_read"])
    print("History", counts, "correct reset pairs", int(correct[clicks].sum()), "of",
          int(clicks.sum()), "max CPU pixel difference", delta,
          issues(history, z["history_read"]), flush=True)
    for key in ("aligned", "shifted"):
        images, keep = aligned_input(history, raw, tail, key == "shifted")
        summary[key] = readings(raw, z[key])[0]
        delta = cpu(model, images, keep, z[key])
        print(key, summary[key], "max CPU pixel difference", delta, issues(raw, z[key]), flush=True)
    summary["pass"] = passed(summary, N)
    require(summary == json.loads((out/"summary.json").read_text()), "Reconstruction counts")
    print("Verified both alignments. Passed the 99% paired reconstruction criterion:", summary["pass"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("out", "vision"):
        parser.add_argument("--"+field, type=Path, required=True)
    verify(**vars(parser.parse_args()))
