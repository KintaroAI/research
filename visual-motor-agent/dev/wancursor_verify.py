"""Task 00470. Replay the factual boards and independently score both Wan renditions."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_verify import cells
from cursor_check import array, require
import eight_verify as game
from ratecontrol_check import exact, manifest, verified
import wanboard_verify as baseline


PARENT = "bc244045076eb7339da1455767487dc1a6610779b3ccc592eeb1db2337678dc0"
N, STEPS = 180, 32


def draw(images, cursor):
    """Expand the cross at the recovered cell center, preserving the overlaid ring."""
    frames = images.reshape(-1, 64, 64)
    enlarged = frames.copy()
    require(((cursor >= 0) & (cursor < 36)).all(), "Invalid cursor location")
    for cell in range(36):
        present = cursor.ravel() == cell
        y, x = 20+8*(cell//6), 12+8*(cell % 6)
        enlarged[present, y-4:y+5, x-1:x+2] = 168
        enlarged[present, y-1:y+2, x-4:x+5] = 168
    enlarged[frames == 246] = 246
    return enlarged.reshape(images.shape)


def originals(data, original):
    """Check all 5,760 teacher transitions, including clicks, then render clean pairs."""
    actions = array(data["actions"], (N, STEPS), np.int8, "actions")
    for name, key in (("anchor", "anchor"), ("original", "source"), ("original", "target"),
                      ("actions", "actions"), ("small", "Wan")):
        exact(data[name], original[key], "vm446 "+key)
    array(data["large"], (N, STEPS, 64, 64), np.uint8, "large Wan outputs")
    states = game.positions(np.concatenate((data["anchor"][:, None], data["original"]), axis=1))
    require((states >= 0).all(), "Unclear ground truth")
    exact(states[:, 24], game.starts()[:N], "move 24 starting layouts")
    patterns = np.concatenate([game.lights(N*k, seed, 4).reshape(N, k, 8, 8)
                               for k, seed in ((24, 46013), (8, 46014))], axis=1)
    anchor = game.feedback(states[:, 0])
    images = game.practice(states, actions, patterns)
    exact(data["anchor"], anchor, "anchor")
    exact(data["original"], images, "original clean frames")
    exact(data["big_anchor"], draw(anchor, states[:, 0, 0]), "large anchor")
    exact(data["enlarged"], draw(images, states[:, 1:, 0]), "large clean frames")
    c, g, b = states[:, 1:].transpose(2, 0, 1)
    ids = np.arange(36)
    return ((ids == c[..., None]) + 2*(ids == g[..., None]) + 4*(ids == b[..., None])).astype(np.uint8)


def read(images, large):
    """Squared-error improvement over a blank tile, with a ring covering the cross."""
    patches = cells(images)
    y, x = np.ogrid[-3:4, -3:4]
    radius, thickness = (4, 1) if large else (2, 0)
    plus = ((np.abs(x) <= thickness) & (np.abs(y) <= radius)) | (
        (np.abs(y) <= thickness) & (np.abs(x) <= radius))
    ring = (6 <= x*x+y*y) & (x*x+y*y <= 12)

    def gain(mask, level):
        value = patches[..., mask].sum(-1, dtype=np.int32)
        return (level-37)*(2*value-(level+37)*int(mask.sum()))

    goal = gain(ring, 246)
    cross = gain(plus, 168)
    together = goal+gain(plus & ~ring, 168)
    obstacle = gain(np.ones_like(plus), 122)
    empty = np.zeros_like(goal)
    scores = np.stack((empty, cross, goal, together, obstacle), axis=-1)
    top = scores.max(-1, keepdims=True)
    labels = np.where((scores == top).sum(-1) == 1, scores.argmax(-1), 5).astype(np.uint8)
    advantage = np.maximum(cross, together)-np.maximum.reduce((empty, goal, obstacle))
    maximum = advantage.max(-1, keepdims=True)
    unique = (advantage == maximum).sum(-1) == 1
    peak = np.where(unique, advantage.argmax(-1), -1).astype(np.int8)
    return labels, peak


def results(images, truth, actions, large):
    labels, peak = read(images, large)
    tied = (labels == 5).any(-1)
    flags = {}
    for field, bit in (("cursor", 1), ("ring", 2), ("blocks", 4)):
        flags[field] = ~tied & ((truth & bit) == (labels & bit)).all(-1)
    board = (labels == truth).all(-1)
    totals = game.read(images)
    issued = np.take_along_axis(totals, actions[..., None], axis=-1)
    winner = (totals >= issued).sum(-1) == 1
    command = winner & (issued[..., 0] >= 7320)
    n = ((labels & 1) != 0).sum(-1)
    position = (truth & 1).argmax(-1)
    flags.update(board=board, winner=winner, command=command, joint=command & board,
                 forced=peak == position, tied=tied, missing=~tied & (n == 0),
                 multiple=~tied & (n > 1), displaced=~tied & (n == 1) & ~flags["cursor"])
    require((sum(flags[k] for k in ("cursor", "missing", "multiple", "displaced", "tied")) == 1).all(),
            "Cursor errors overlap")
    return dict(labels=labels, peak=peak, **flags)


def paired(x, y):
    """Encode a matched pair as 0 neither, 1 gained, 2 lost, 3 both."""
    frequencies = np.bincount((2*x+y).ravel(), minlength=4)
    return dict(zip(("neither", "gained", "lost", "both"), frequencies.tolist(), strict=True))


def verify(out, parent):
    hashes = manifest(parent, PARENT)
    old = game.load(verified(parent, hashes, "Warm.npz"))
    expected = json.loads(verified(parent, hashes, "summary.json").read_text())["Warm"]["Wan"]
    source = json.loads(verified(parent, hashes, "run.json").read_text())
    config = json.loads((out/"run.json").read_text())
    settings = dict(span=9, stroke=3, ring_on_top=True, intensity=168, warm=hashes["Warm.npz"],
                    files=source["files"], batch=source["batch"], revision=source["revision"])
    require(all(config[k] == value for k, value in settings.items()), "Changed experiment settings")
    data = game.load(out/"Warm.npz")
    truth = originals(data, old)
    overlap = (truth == 3).any(-1)
    recorded = game.load(out/"scores.npz")
    exact(recorded["truth"], truth, "true tile classes")
    exact(recorded["overlap"], overlap, "cursor and ring overlap")
    actions = data["actions"]
    last = np.broadcast_to(np.arange(STEPS) >= STEPS-8, actions.shape)
    groups = dict(all=np.ones_like(last), tail=last, overlap=last & overlap, separate=last & ~overlap)
    summary, metrics = {}, {}
    for name, key in (("small", "original"), ("large", "enlarged")):
        target, decoded = data[key], data[name]
        exact(read(target, name == "large")[0], truth, name+" clean labels")
        fields = results(decoded, truth, actions, name == "large")
        for label, values in fields.items():
            field = name+"_"+label
            exact(recorded[field], values, field)
        flags = metrics[name] = {k: v for k, v in fields.items() if v.dtype == bool}
        difference = np.abs(decoded.astype(np.int16)-target).sum((-1, -2))
        row = summary[name] = baseline.counts(dict(error=difference, **flags), actions)
        for kind in ("overlap", "separate"):
            use = groups[kind]
            row[kind] = dict(frames=int(use.sum()), mae=float(difference[use].mean()/4096),
                             **{k: int(v[use].sum()) for k, v in flags.items()})
        if name == "small":
            baseline.compare(expected, row, "original Wan readout")
        print(name, "last eight", row["tail"], "overlap", row["overlap"], flush=True)
    comparisons = summary["paired"] = {}
    for name, use in groups.items():
        comparisons[name] = {k: paired(value[use], metrics["large"][k][use])
                             for k, value in metrics["small"].items()}
        if name in ("all", "tail"):
            comparisons[name]["all_joint"] = paired(*[(~use | x["joint"]).all(-1) for x in metrics.values()])
    require(summary == json.loads((out/"summary.json").read_text()), "Incorrect scores or paired counts")
    print("Matched vm446 and checked every clean frame, decoded tile, command and paired comparison.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent"):
        parser.add_argument("--"+name, type=Path, required=True)
    verify(**vars(parser.parse_args()))
