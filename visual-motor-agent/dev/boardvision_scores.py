"""Task 00452. Score every decoded frame against clean, unblurred board and command pixels."""
import argparse
from pathlib import Path

import numpy as np

from cursor_check import array, require
from folio_eval import archive

TICKS = (500, 3000, 6000, 12000, 20000)
SIGMAS = (0, 25, 50, 75)
GROUPS = ("empty", "blocked", "overlap")
COMMANDS = np.array(list("UDLRC"), "S1")
# Midpoint of an unlit square (48) and a 48-of-64 lit square (180.75).
THRESHOLD = (48 + (48*225+16*48)/64)/2


def templates():
    """The five original 7x7 sprites, generated independently of the vision system."""
    y, x = np.mgrid[-3:4, -3:4]
    cross = ((x == 0) & (abs(y) <= 2)) | ((y == 0) & (abs(x) <= 2))
    ring = (6 <= x*x+y*y) & (x*x+y*y <= 12)
    book = np.full((5, 7, 7), 37, np.int32)
    book[[1, 3]] = np.where(cross, 168, 37)
    book[[2, 3]] = np.where(ring, 246, book[[2, 3]])
    book[4] = 122
    return book.reshape(5, 49)


def tiles(frames):
    # Discard the leading one-pixel gutters in each 8x8 cell.
    board = frames[..., 16:64, 8:56]
    cells = board.reshape(len(board), 4, 6, 8, 6, 8).swapaxes(3, 4)
    return cells[..., 1:, 1:].reshape(len(board), 4, 36, 49)


def objects(cells, starts):
    """Nearest raw tile by exact integer SSE. Reject a tie or any missing or extra object."""
    book = templates()
    # The omitted squared magnitude of the observed tile is constant across classes.
    errors = (book*book).sum(1, dtype=np.int32) - 2*(cells.astype(np.int32) @ book.T)
    nearest = errors.argmin(-1)
    ties = ((errors == errors.min(-1, keepdims=True)).sum(-1) > 1).any(-1)
    locations = starts[:, :, None] == np.arange(36)
    masks = ((nearest == 1) | (nearest == 3), (nearest == 2) | (nearest == 3), nearest == 4)
    correct = [(present == locations[:, None, k]).all(-1) & ~ties for k, present in enumerate(masks)]
    exact = np.logical_and.reduce(correct)
    return dict(exact_frames=exact.sum(1), exact_clips=exact.all(1), tied_frames=ties.sum(1),
                **{k+"_frames": v.sum(1) for k, v in zip(("cursor", "goal", "block"), correct, strict=True)})


def edges(clean, delta):
    """Pool signed-difference errors over both axes. Include only strong edges of the target."""
    count, error = np.zeros((2, len(clean)), np.int64)
    for axis in (-1, -2):
        selected = np.abs(np.diff(clean, axis=axis)) >= 64
        count += selected.sum((1, 2, 3))
        error += (np.abs(np.diff(delta, axis=axis))*selected).sum((1, 2, 3), dtype=np.int64)
    return count, error


def commands(frames, delta, actions):
    def patches(images):
        return np.stack([images[:, :, 4:12, x:x+8] for x in range(8, 49, 10)], axis=1)

    truth = actions[:, None] == COMMANDS
    lit = actions != b"?"
    require(np.array_equal(truth.any(1), lit), "Unknown target action")
    totals = patches(frames).sum((2, 3, 4), dtype=np.int32)
    peak = totals.max(1)
    tied = (totals == peak[:, None]).sum(1) != 1
    # Read lit commands by ordinary argmax. Detect false lights separately, even in a tie.
    correct = lit & ~tied & (COMMANDS[totals.argmax(1)] == actions)
    bright = peak >= THRESHOLD*256
    pattern = np.abs(patches(delta)).sum((2, 3, 4), dtype=np.int64)
    return dict(lit=lit, unlit=~lit, command_correct=correct, false_positive=~lit & bright,
                lit_ties=lit & tied, lit_below_threshold=lit & ~bright,
                command_error=(pattern*truth).sum(1))


def measure(frames, target, starts, actions):
    """Per-clip integer numerators and denominators. Average only once after pooling."""
    clean = target.astype(np.int16)
    delta = frames-clean
    board = delta[..., 16:64, 8:56]
    count, edge_error = edges(clean[..., 16:64, 8:56], board)
    occupied = (starts[:, :, None] == np.arange(36)).any(1)
    tile_error = np.abs(tiles(delta)).sum((1, 3), dtype=np.int64)
    return dict(pixel_error=np.abs(delta).sum((1, 2, 3), dtype=np.int64),
                board_error=np.abs(board).sum((1, 2, 3), dtype=np.int64),
                edges=count, edge_error=edge_error, object_pixels=occupied.sum(1)*4*49,
                object_error=(tile_error*occupied).sum(1),
                **objects(tiles(frames), starts), **commands(frames, delta, actions))


def summarize(counts, mask):
    clips = int(mask.sum())
    row = {k: int(v[mask].sum()) for k, v in counts.items()}
    row.update(clips=clips, frames=4*clips)
    denominators = dict(pixel=4*clips*64*64, board=4*clips*48*48, object=row["object_pixels"],
                        edge=row["edges"], command=row["lit"]*256)
    for name, n in denominators.items():
        error = row.pop(name+"_error")
        row[name+"_mae"] = error/n if n else None
    return row


def score(frames, target, starts, actions, groups, batch=64):
    n = len(starts)
    array(frames, (n, 4, 64, 64), np.uint8, "decoded images")
    array(target, frames.shape, np.uint8, "target images")
    chunks = []
    for i in range(0, n, batch):
        s = slice(i, i+batch)
        chunks.append(measure(frames[s], target[s], starts[s], actions[s]))
    counts = {k: np.concatenate([chunk[k] for chunk in chunks]) for k in chunks[0]}
    result = summarize(counts, np.ones(n, bool))
    result["groups"] = {name: summarize(counts, groups == name.encode()) for name in GROUPS}
    require(sum(r["clips"] for r in result["groups"].values()) == n, "Unknown test group")
    return result


def decision(clean, denoise):
    """Crispness is tested on clean inputs. Robustness compares matched sigma-50 trials."""
    def commands_pass(row):
        return 100*row["command_correct"] >= 99*row["lit"]

    def crisp(row):
        return (100*row["exact_clips"] >= 99*row["clips"] and row["edge_mae"] <= 10
                and commands_pass(row))

    a, b, noisy = clean["0"], denoise["0"], denoise["50"]
    require(a["clips"] == b["clips"], "Different clean test sizes")
    lost = a["exact_clips"]-b["exact_clips"]
    gain = clean["50"]["edge_mae"]-noisy["edge_mae"]
    conditions = dict(noisy_boards=100*noisy["exact_clips"] >= 95*noisy["clips"],
                      noisy_commands=commands_pass(noisy), sharper=gain > 0, clean_guard=100*lost < a["clips"])
    return dict(crisp=dict(Clean=crisp(a), Denoise=crisp(b)), denoise=all(conditions.values()),
                conditions=conditions, clean_loss_pp=100*lost/a["clips"], edge_gain=gain)


def change(before, after):
    """Final minus 12k. A positive error change represents deterioration."""
    return {k: after[k]-before[k] for k in ("exact_frames", "exact_clips", "pixel_mae", "board_mae",
            "object_mae", "edge_mae", "command_correct", "false_positive", "command_mae")}


def run(out):
    n = 1224
    arms = {}
    with np.load(out/"samples.npz", allow_pickle=False) as data:
        starts = array(data["starts"], (n, 3), np.int16, "starts")
        groups = array(data["group"], (n,), "S8", "groups")
        actions = array(data["actions"], (n,), "S1", "commands")
        target = array(data["target"], (n, 4, 64, 64), np.uint8, "clean targets")
        require(np.array_equal(starts[:612], starts[612:]) and
                np.array_equal(groups, np.tile(np.repeat(np.array(GROUPS, "S8"), [180, 360, 72]), 2))
                and np.array_equal(actions == b"?", np.arange(n) < 612), "Different held-out splits")
        for name, ticks in (("Input", (0,)), ("Shared", (0,)), ("Clean", TICKS), ("Denoise", TICKS)):
            arms[name] = {}
            for t in ticks:
                rows = arms[name][str(t)] = {}
                for sigma in SIGMAS:
                    if name == "Input":
                        frames = data[f"input_{sigma}"]
                        if sigma == 0:
                            np.testing.assert_array_equal(frames, target)
                    else:
                        with np.load(out/f"recon/{name}_{t}_{sigma}.npz", allow_pickle=False) as recon:
                            frames = recon["frames"]
                    row = rows[str(sigma)] = score(frames, target, starts, actions, groups)
                    del frames
                    print(name, t, sigma, "clips", row["exact_clips"], "commands", row["command_correct"],
                          "edge MAE", row["edge_mae"], flush=True)
    reference = arms["Input"]["0"]["0"]
    require(reference["exact_clips"] == n and reference["command_correct"] == 612 and
            not reference["false_positive"], "Failed clean readback")
    decisions = {str(t): decision(arms["Clean"][str(t)], arms["Denoise"][str(t)]) for t in TICKS}
    stability = {k: {str(s): change(arms[k]["12000"][str(s)], arms[k]["20000"][str(s)])
                     for s in SIGMAS} for k in ("Clean", "Denoise")}
    archive(out/"summary.json", dict(number=437, threshold=THRESHOLD, arms=arms,
                                   decision=decisions, stability=stability), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
