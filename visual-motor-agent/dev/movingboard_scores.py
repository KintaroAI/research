"""Task 00459. Match each action to its own decoded frame, then require the whole sequence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from boardvision_scores import THRESHOLD, edges
from cursor_check import array, require
from folio_eval import archive
from manyblocks_scores import read
from movingboard_eval import ARMS, DISPLAYS, MASKS, SAVES, SIGMAS, samples
import visionloop_scores as loop
from visionloop_objects import classify


def readout(images, starts, actions, lit):
    """CPU reference independent of the CUDA bit packing and temporal indexing."""
    labels = classify(images)
    tied = (labels == 5).any(-1)
    cells = starts[:, 1:, :, None] == np.arange(36)
    cursor = ((np.isin(labels, (1, 3)) == cells[:, :, 0]).all(-1) & ~tied)
    goal = ((np.isin(labels, (2, 3)) == cells[:, :, 1]).all(-1) & ~tied)
    block = (((labels == 4) == cells[:, :, 2:].any(2)).all(-1) & ~tied)
    squares = np.stack([images[..., 4:12, x:x+8].sum((-2, -1)) for x in range(8, 49, 10)], axis=-1)
    peak = squares.max(-1)
    ties = (squares == peak[..., None]).sum(-1) > 1
    winner = lit & ~ties & (squares.argmax(-1) == actions)
    return dict(exact=cursor & goal & block, cursor=cursor, goal=goal, block=block, tied=tied,
                winner=winner, bright=peak >= THRESHOLD*64, command_tie=lit & ties)


def validate(trace, lit, n, steps=1000):
    base = {k: v for k, v in trace.items() if k not in MASKS}
    loop.validate(base, np.full(n, lit, bool), steps)
    for key in MASKS:
        array(trace[key], (steps, n, 4), bool, key)
    for key in MASKS[:5]:
        require(np.array_equal(trace[key].sum(-1), trace[key+"_frames"]), "Frame count mismatch "+key)
    require(np.array_equal(trace["exact"], trace["cursor"] & trace["goal"] & trace["block"]),
            "Inconsistent object masks")
    require(np.array_equal(trace["winner"].all(-1), trace["command_correct"]), "Wrong command count")
    require(np.array_equal(trace["bright"].any(-1) & (not lit), trace["false_positive"]),
            "Wrong false positives")
    require(np.array_equal((~trace["bright"]).any(-1) & lit, trace["lit_below_threshold"]),
            "Wrong low brightness")


def command(masks, lit):
    if lit:
        return masks["winner"], masks["winner"] & masks["bright"]
    dark = ~masks["bright"]
    return dark, dark


def cohorts(trace, lit):
    identity, strict = command(trace, lit)
    board = trace["exact"].all(-1)
    return dict(board=board, command=identity.all(-1), strict_command=strict.all(-1),
                joint=board & strict.all(-1),
                **{k: trace[k].all(-1) for k in ("cursor", "goal", "block")})


def score(images, target, starts, actions, counts, lit, trace=None, truth=None, step=0):
    n = len(counts)
    array(images, (n, 4, 64, 64), np.uint8, "snapshot")
    masks = readout(images, starts, actions, lit)
    _, masks["strict"] = command(masks, lit)
    masks["joint"] = masks["strict"] & masks["exact"]
    delta = images.astype(np.int16)-target
    board = delta[..., 16:, 8:56]
    edge_count, edge_error = edges(target[..., 16:, 8:56].astype(np.int16), board)
    pixel_error = np.abs(delta).sum((1, 2, 3))
    board_error = np.abs(board).sum((1, 2, 3))
    if step:
        for key in MASKS:
            require(np.array_equal(masks[key], trace[key][step-1]), f"{key} disagrees on pass {step}")
        for key, value in (("pixel_error", pixel_error), ("board_error", board_error)):
            require(np.array_equal(value, trace[key][step-1]), f"{key} disagrees on pass {step}")

    def frames(take):
        return dict(frames=int(take.sum()), **{k+"_frames": int(v[take].sum()) for k, v in masks.items()})

    def subset(take):
        clips = int(take.sum())
        row = frames(np.broadcast_to(take[:, None], actions.shape))
        for k in ("exact", "cursor", "goal", "block", "strict", "joint"):
            row[k+"_clips"] = int(masks[k][take].all(1).sum())
        lights = masks["bright"][take]
        ne = int(edge_count[take].sum())
        row.update(clips=clips, command_correct=int(masks["winner"][take].all(1).sum()),
                   false_positive=0 if lit else int(lights.any(1).sum()),
                   lit_below_threshold=int((~lights).any(1).sum()) if lit else 0,
                   pixel_mae=int(pixel_error[take].sum())/(clips*loop.FULL),
                   board_mae=int(board_error[take].sum())/(clips*loop.BOARD),
                   edges=ne, edge_mae=int(edge_error[take].sum())/ne if ne else None)
        if step:
            row["history"] = {k: loop.history(v[:step, take]) for k, v in truth.items()}
        return row

    result = subset(np.ones(n, bool))
    result["by_count"] = {str(k): subset(counts == k) for k in np.unique(counts)}
    result["by_position"] = {str(j+1): frames(np.broadcast_to(np.arange(4) == j, actions.shape))
                             for j in range(4)}
    result["by_command"] = {code: frames(actions == j) for j, code in enumerate("UDLRC")}
    return result


def decision(rows):
    """The 99% target is for all four boards and the correct light status on all frames."""
    n = rows["1"]["clips"]
    h = rows["1000"]["history"]["joint"]
    return dict(first_pass=100*rows["1"]["joint_clips"] >= 99*n,
                endpoint=100*h["endpoint"] >= 99*n, uninterrupted=100*h["uninterrupted"] >= 99*n)


def run(out, arm):
    folder = out/arm
    data = samples(out)
    args = data["starts"], data["actions"], data["counts"]
    arms, decisions = {}, {}
    with ThreadPoolExecutor(3) as pool:
        for display in DISPLAYS:
            lit = display == "Speckled"
            target = data[display+"_0"]
            arms[display], decisions[display] = {}, {}
            for sigma in map(str, SIGMAS):
                key = f"{display}_{sigma}"
                with np.load(folder/f"trace_{key}.npz", allow_pickle=False) as f:
                    trace = dict(f)
                validate(trace, lit, len(target))
                truth = cohorts(trace, lit)
                rows = arms[display][sigma] = {}
                rows["0"] = score(data[key], target, *args, lit)

                def saved(step):
                    images = read(folder/f"frames/{key}_{step}.npz")
                    return score(images, target, *args, lit, trace, truth, step)

                for step, row in zip(SAVES, pool.map(saved, SAVES), strict=True):
                    rows[str(step)] = row
                    print(arm, key, step, "boards", row["exact_clips"], "command", row["strict_clips"],
                          "joint", row["joint_clips"], "uninterrupted",
                          row["history"]["joint"]["uninterrupted"], flush=True)
                decisions[display][sigma] = decision(rows)
    archive(folder/"summary.json", dict(number=444, training_arm=arm, threshold=THRESHOLD,
                                        arms=arms, decision=decisions), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    run(**vars(parser.parse_args()))
