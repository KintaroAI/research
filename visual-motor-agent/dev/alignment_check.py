"""Task 00298. CPU reconstruction of held inputs, forecast timing and open readings."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import cross_check as cross
import folio_check as F
from folio_check import require
from shift_check import grids, IDS, pixels
from suffix_model import DIGESTS


METHODS = ("Raw", "Alignment", "Fixed")


def repeats(history):
    """Count complete runs between changes, excluding both partial ends."""
    require(history.shape[1] == 24, "Need exactly 24 observations")
    result = np.zeros(len(history), np.uint8)
    for i, clip in enumerate(history):
        edges = np.flatnonzero((clip[1:] != clip[:-1]).reshape(23, -1).any(1)) + 1
        if len(edges) >= 3:
            a, b = np.diff(edges[-3:])
            if a == b and b >= 4:
                result[i] = max(0, edges[-1] - 20)
    return result


def extend(x, k):
    """Make a virtual input at time t+k by concatenation. No supplied future."""
    require(x.shape[1] == 24 and k.shape == (len(x),) and ((0 <= k) & (k <= 3)).all(),
            "Invalid extension")
    return np.stack([np.concatenate([row[n:], np.repeat(row[-1:], n, axis=0)])
                     for row, n in zip(x, k, strict=True)])


def restore(last, future, k):
    """Translate results from virtual time back to the original eight deadlines."""
    return np.stack([np.concatenate([np.repeat(frame[None], n, axis=0), sequence[:8-int(n)]])
                     for frame, sequence, n in zip(last, future, k, strict=True)])


def continuous(actions):
    """Render a single unbroken tape per board, including four earlier A transitions."""
    start = grids()[:4]
    pages = [np.roll(start, i, axis=-1) for i in range(-4, 1)]
    for act in actions:
        last = pages[-1]
        pages.append(cross.NEXT[last] if act else np.roll(last, 1, axis=-1))
    pages = np.stack(pages, axis=1)
    tape = np.repeat(pages, 7, axis=1)
    # At age zero the 24-frame window ends at tick 28 of this tape.
    windows = np.lib.stride_tricks.sliding_window_view(tape, 24, axis=1).swapaxes(-1, -2)
    clips = np.stack([windows[:, 5+age:5+age+7*len(actions):7] for age in range(7)])
    return clips, pages[:, 5:]


def glyphs(images):
    """Independent integer template matching at the original deadline."""
    flat = images.reshape(-1, 64, 64)
    ids = np.empty((len(flat), 16), np.uint8)
    for start in range(0, len(flat), 256):
        rows = slice(start, start + 256)
        tiles = flat[rows].reshape(-1, 4, 16, 4, 16).swapaxes(2, 3)
        ids[rows] = F.identify(tiles.reshape(-1, 16, 16, 16))[0]
    return ids.reshape(*images.shape[:-2], 16)


def near_frames(a, b):
    """Allow CPU/GPU rounding, checking each frame separately in byte units."""
    require(a.shape == b.shape and a.dtype == b.dtype == np.uint8, "Wrong image layout")
    mse = np.square(a.astype(np.float32) - b).mean((-2, -1))
    require(mse.max() < 1, "Forecast differs by at least one intensity unit RMS")


def validate(data, n, history):
    loss, copies, frames = (data[k] for k in ("loss", "copies", "pixels"))
    require(loss.shape == (n, 2, 2) and loss.dtype == np.float32 and np.isfinite(loss).all()
            and (loss >= 0).all(), "Invalid evidence")
    require(frames.shape == (3, n, 2, 64, 64) and frames.dtype == np.uint8, "Invalid pixels")
    np.testing.assert_array_equal(copies, repeats(history), strict=True)
    for key in ("pixels", "guesses"):
        if key in data:
            for arm, count in ((0, 0), (2, 3)):
                mask = copies == count
                np.testing.assert_array_equal(data[key][1, mask], data[key][arm, mask])
    return (loss[:, 1].sum(1) < loss[:, 0].sum(1)).astype(np.uint8)


@torch.inference_mode()
def replay(model, source, name, history, data):
    """A new 64-row batch spans all ages and includes the displayed examples."""
    examples = np.array([0]) if name == "Discs" else np.arange(7) * 128
    if name == "Stream":
        examples = np.array([2048*a + 512*b + t for a in range(7)
                             for b in range(4) for t in (0, 11)])
    rest = np.setdiff1d(np.arange(len(history)), examples)
    rows = np.r_[examples, rest[np.linspace(0, len(rest)-1, 64-len(examples), dtype=int)]]
    raw = history[rows]
    x = raw if name == "Discs" else pixels(raw)
    short = model.codes(torch.from_numpy(x[:, :16]))
    withheld = model.codes(torch.from_numpy(x[:, 16:]))
    for j, t in enumerate(DIGESTS):
        cross.restore(source / "Reduced", t, model)
        latent = short[:, 3:] + model.predictor.ahead_block(short)
        a = (latent-withheld).double().square().flatten(1).mean(1)
        b = (model.paint(latent).double()-x[:, 16:].astype(float)/255).square().flatten(1).mean(1)
        np.testing.assert_allclose(np.column_stack([a, b]), data["loss"][rows, j],
                                   atol=1e-6, rtol=1e-5)
        for arm, k in enumerate((np.zeros(64, int), repeats(x), np.full(64, 3))):
            z = model.codes(torch.from_numpy(extend(x, k)))
            pred = model.paint(z[:, 5:] + model.predictor.ahead_block(z))
            frames = (pred*255).round().clamp(0, 255).byte().numpy()
            movie = restore(x[:, -1], frames, k)
            near_frames(movie[:, 7 if name == "Discs" else 6], data["pixels"][arm, rows, j])
            if name != "Stream":
                near_frames(movie[:len(examples)], data["sample"][arm, :, j])
            if name in ("A", "D"):
                np.testing.assert_array_equal(glyphs(movie), data["guesses"][arm, rows, j])


def compare_parent(parent, source, name, data, choice):
    with np.load(parent/"choices.npz") as f:
        np.testing.assert_array_equal(choice, f["Suffix_" + name], strict=True)
    with np.load(parent/"evidence.npz") as f:
        np.testing.assert_allclose(data["loss"], f[name+"_loss"].swapaxes(0, 1),
                                   atol=.0001, rtol=.0001)
    for j, tick in enumerate(DIGESTS):
        with np.load(source/"Reduced"/f"{name}_forecast_{tick}.npz") as f:
            old = f["pixels"].reshape(len(choice), 8, 64, 64)
        near_frames(data["pixels"][0, :, j], old[:, 7 if name == "Discs" else 6])
    with np.load(parent/"Suffix.npz") as f:
        prior = f[name].reshape(-1, 64, 64)
    near_frames(data["pixels"][0, np.arange(len(choice)), choice], prior)


def letters(data, choice, history, truth, scores):
    guesses = data["guesses"]
    require(guesses.shape == (3, 896, 2, 8, 16) and guesses.dtype == np.uint8 and
            guesses.max() <= F.BLANK, "Invalid letter readings")
    np.testing.assert_array_equal(guesses[:, :, :, 6], glyphs(data["pixels"]))
    for arm, k in ((1, data["copies"]), (2, np.full(len(choice), 3))):
        for step in range(3):
            mask = k > step
            expected = IDS[history[mask, -1]]
            for j in range(2):
                np.testing.assert_array_equal(guesses[arm, mask, j, step], expected)
    hits = guesses[:, np.arange(len(choice)), choice] == truth
    for arm, row in enumerate(scores):
        counts = hits[arm].sum((0, 2))
        require(row["total"] == 14336 and row["correct"] == counts[6] and
                row["horizons"] == counts.tolist(), "Wrong letter counts")
    return hits[:, :, 6]


def follow(initial, costs):
    """One completed +7 forecast can influence only the following decision."""
    path = np.empty(costs.shape[:-1], np.uint8)
    path[..., 0] = initial
    for i in range(1, path.shape[-1]):
        a, d = costs[..., i-1, 0], costs[..., i-1, 1]
        path[..., i] = np.where(a == d, path[..., i-1], d < a)
    return path


def stream(data, choice, history, crossing, targets, routes, scores):
    with np.load(crossing/"rapid_short.npz") as f:
        acts, original, index = f["actual"][0], f["route"][0, :, 1], f["index"][0]
    with np.load(crossing/"cache.npz") as f:
        np.testing.assert_array_equal(history[3, :, :, -1], f["boards"][index])
        np.testing.assert_array_equal(choice.reshape(7, 4, 512)[3], f["cue"][index])
        near_frames(data["pixels"][0].reshape(7, 4, 512, 2, 64, 64)[3], f["pixels"][index])
    require(routes.shape == (3, 14336) and routes.dtype == np.uint8, "Invalid stream paths")
    initial = choice.reshape(7, 4, 512)[:, :, 0]
    goal = pixels(targets)
    for arm, row in enumerate(scores):
        images = data["pixels"][arm].reshape(7, 4, 512, 2, 64, 64)
        costs = np.empty((7, 4, 512, 2), np.int64)
        for i, frames in enumerate(images):
            delta = frames.astype(np.int32) - goal[:, :, None]
            costs[i] = (delta ** 2).sum((-2, -1))
        path = follow(initial, costs)
        np.testing.assert_array_equal(path.ravel(), routes[arm])
        if arm == 0:
            np.testing.assert_array_equal(path[3], original)
        misses = (glyphs(images) != IDS[targets][None, :, :, None]).sum(-1)
        actual = np.take_along_axis(misses, path[..., None], axis=3).sum((1, 2, 3))
        ideal = np.take_along_axis(misses, acts[None, None, :, None], axis=3).sum((1, 2, 3))
        require(row == dict(misses=int(actual.sum()), by_age=actual.tolist(),
                            informed=ideal.tolist()), "Wrong continuous counts")


def advance(rows):
    base, held = rows[:2]
    joint = np.subtract(held["joint"]["by_age"], base["joint"]["by_age"])
    food = held["Discs"]["food"]["hits"] - base["Discs"]["food"]["hits"]
    return bool(100*joint[0] >= 30*1907 and 100*joint[1:].sum() >= -11442 and
                100*abs(food) <= 2048 and held["Stream"]["misses"] < base["Stream"]["misses"])


def check(out, vision, source, parent, crossing):
    torch.use_deterministic_algorithms(True)
    model = F.initial(vision)
    for t, digest in DIGESTS.items():
        with (source/"Reduced"/f"{t}.pt").open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == digest, "Wrong predictor")
    summary = json.loads((out/"summary.json").read_text())
    rows = [summary["results"][method] for method in METHODS]
    with np.load(out/"routes.npz") as f:
        routes = dict(f)
    answers, hits = {}, {}
    for name in ("A", "D", "Discs", "Stream"):
        if name == "Stream":
            with np.load(crossing/"rapid_short.npz") as f:
                clips, targets = continuous(f["actual"][0])
            history = clips.reshape(-1, 24, 16)
        elif name == "Discs":
            blocks = []
            for recording in cross.recordings():
                e, s = recording.regular()
                blocks.append(recording.frames[e[:, None], s[:, None]+np.arange(-23, 1)])
            history = np.concatenate(blocks)
        else:
            past, future = cross.letters(name)[:2]
            history = past.reshape(-1, 24, 16)
            truth = IDS[future.reshape(-1, 8, 16)]
            answers[name] = truth[:, 6]
        with np.load(out/f"{name}.npz") as f:
            data = dict(f)
        choice = validate(data, len(history), history)
        require(summary["extensions"][name] == np.bincount(data["copies"], minlength=4).tolist(),
                "Wrong extension counts")
        replay(model, source, name, history, data)
        scores = [r[name] for r in rows]
        if name != "Stream":
            np.testing.assert_array_equal(choice, routes[name], strict=True)
            compare_parent(parent, source, name, data, choice)
        if name == "Stream":
            stream(data, choice, clips, crossing, targets, routes[name], scores)
        elif name == "Discs":
            for arm, row in enumerate(scores):
                cross.check_metric(data["pixels"][arm, np.arange(len(choice)), choice], row)
        else:
            hits[name] = letters(data, choice, history, truth, scores)
        print(name, len(history), "choices, deadline counts and 64 CPU histories checked", flush=True)
    conflict = answers["A"] != answers["D"]
    require((conflict.reshape(7, -1).sum(1) == 1907).all(), "Wrong paired targets")
    joint = (hits["A"] & hits["D"] & conflict).reshape(3, 7, -1).sum(2)
    for row, counts in zip(rows, joint, strict=True):
        require(row["joint"] == dict(total=13349, correct=int(counts.sum()), by_age=counts.tolist()),
                "Wrong conflict counts")
    require(summary["advance"] is advance(rows), "Wrong decision")
    print("Joint hits, prior comparisons and decision confirmed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "vision", "source", "parent", "crossing"):
        parser.add_argument("--"+key, type=Path, required=True)
    check(**vars(parser.parse_args()))
