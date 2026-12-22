"""Task 00299. Reconstruct visible intervals, readout times, routes and open counts on CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from alignment_check import extend, follow, glyphs, near_frames
import cross_check as cross
import folio_check as F
from folio_check import require
from shift_check import grids, IDS, pixels
from suffix_model import DIGESTS

METHODS = ("Raw", "Alignment", "Middle", "Combined")


def board_clips(rule, duration):
    """Repeat whole pages from five changes before the last observation to two after."""
    pages = cross.pages(rule, grids())[np.arange(-5, 3) % 16]
    tape = np.repeat(pages, duration, axis=0)
    first = 5*duration - 23
    clips = np.stack([tape[t:t+32].swapaxes(0, 1) for t in range(first, first+duration)])
    return clips[:, :, :24].reshape(-1, 24, 16), IDS[clips[:, :, 24:].reshape(-1, 8, 16)]


def continuous(actions, board):
    opening = grids()[board]
    pages = list(cross.pages("D", opening)[-4:]) + [opening]
    for act in actions:
        pages.append(cross.NEXT[pages[-1]] if act else np.roll(pages[-1], 1))
    tape = np.repeat(pages, 7, axis=0)
    windows = np.lib.stride_tricks.sliding_window_view(tape, 24, axis=0).swapaxes(1, 2)
    clips = np.stack([windows[start:start+7*len(actions):7] for start in range(5, 12)])
    return clips.reshape(-1, 24, 16), np.array(pages[5:])


def timing(history):
    """Ignore the first and final partial runs. Only a pair of equal complete runs counts."""
    require(history.shape[1] == 24, "Expected exactly 24 observations")
    period, age, copies = np.zeros((3, len(history)), np.uint8)
    for i, clip in enumerate(history):
        changes = (clip[:-1] != clip[1:]).reshape(23, -1).any(1)
        lengths = np.diff(np.r_[0, 1+np.flatnonzero(changes), 24])
        if len(lengths) >= 4 and lengths[-3] == lengths[-2] >= 4:
            period[i], age[i] = lengths[-2], lengths[-1]-1
            copies[i] = max(0, 4-lengths[-1])
    return period, age, copies


def deadlines(period, age, copies, middle):
    """Map deadlines to model offsets 0..7. Index 8 denotes the last visible frame."""
    index = np.empty((len(period), 8), int)
    for i, (width, phase, shift) in enumerate(zip(period, age, copies, strict=True)):
        width, phase, shift = map(int, (width, phase, shift))
        slots = np.arange(1, 9) + shift
        start = width - phase
        for t in range(1, 9):
            if not middle or not width:
                index[i, t-1] = t-1-shift if t > shift else 8
            elif t < start:
                index[i, t-1] = 8
            else:
                while t >= start + width:
                    start += width
                # Half-open interval [start, end). Later of the two central frames.
                end = start + width
                index[i, t-1] = np.abs(slots - (start+end)//2).argmin()
    return index


def transport(last, model, index):
    sequence = np.concatenate([model, last[:, None]], axis=1)
    return sequence[np.arange(len(index))[:, None], index]


def all_letters(history, guesses, clocks):
    """Recover all eight virtual outputs even when their original deadlines exceed +8.

    For these regular histories the input shifted by k repeats is identical to the
    raw input k ages later. Verify that equality before using the archived outputs.
    """
    require(guesses.shape == (4, len(history), 2, 8, 16) and guesses.dtype == np.uint8
            and guesses.max() <= F.BLANK, "Invalid letter forecasts")
    period, age, copies = clocks
    last = np.repeat(IDS[history[:, -1, None]], 2, axis=1)
    for arm in (1, 2, 3):
        k = copies if arm % 2 else np.zeros_like(copies)
        rows = np.arange(len(history)) + 128*k.astype(int)
        np.testing.assert_array_equal(extend(history, k), history[rows])
        expected = transport(last, guesses[0, rows].swapaxes(1, 2),
                             deadlines(period, age, k, arm >= 2))
        np.testing.assert_array_equal(guesses[arm], expected.swapaxes(1, 2))


def validate(history, data):
    n = len(history)
    clocks = timing(history)
    for key, expected in zip(("period", "age", "copies"), clocks, strict=True):
        np.testing.assert_array_equal(data[key], expected, strict=True)
    loss, frames = data["loss"], data["pixels"]
    require(loss.shape == (n, 2, 2) and loss.dtype == np.float32
            and np.isfinite(loss).all() and (loss >= 0).all(), "Invalid prefix evidence")
    require(frames.shape == (4, n, 2, 64, 64) and frames.dtype == np.uint8, "Wrong pixels")
    for a, b, mask in ((0, 1, clocks[2] == 0), (2, 3, clocks[2] == 0), (0, 2, clocks[0] == 0)):
        np.testing.assert_array_equal(frames[a, mask], frames[b, mask])
    if "guesses" in data:
        all_letters(history, data["guesses"], clocks)
        np.testing.assert_array_equal(glyphs(frames), data["guesses"][:, :, :, 6])
    return (loss[:, 1].sum(1) < loss[:, 0].sum(1)).astype(np.uint8)


@torch.inference_mode()
def replay(model, source, key, history, data):
    """One newly assembled CPU batch for each world. Check both frozen predictors."""
    stream = key.startswith("Stream")
    examples = np.arange(0, len(history), 512 if stream else 128)
    if key == "Discs":
        examples = np.array([0])
    rest = np.setdiff1d(np.arange(len(history)), examples)
    rows = np.r_[examples, rest[np.linspace(0, len(rest)-1, 64-len(examples), dtype=int)]]
    x = history[rows] if key == "Discs" else pixels(history[rows])
    period, age, copies = timing(x)
    z = model.codes(torch.from_numpy(x))
    ahead = model.codes(torch.from_numpy(extend(x, copies)))
    for expert, tick in enumerate(DIGESTS):
        cross.restore(source / "Reduced", tick, model)
        prediction = z[:, 3:4] + model.predictor.ahead_block(z[:, :4].contiguous())
        a = (prediction - z[:, 4:]).double().square().flatten(1).mean(1)
        b = (model.paint(prediction).double() - torch.from_numpy(x[:, 16:]).double()/255)
        cost = np.column_stack([a, b.square().flatten(1).mean(1)])
        np.testing.assert_allclose(cost, data["loss"][rows, expert], atol=1e-6, rtol=1e-5)
        for shifted, latent in enumerate((z, ahead)):
            frames = model.paint(latent[:, 5:] + model.predictor.ahead_block(latent))
            future = (frames*255).round().clamp(0, 255).byte().numpy()
            for arm in (shifted, shifted+2):
                idx = deadlines(period, age, shifted*copies, arm >= 2)
                movie = transport(x[:, -1], future, idx)
                near_frames(movie[:, 7 if key == "Discs" else 6], data["pixels"][arm, rows, expert])
                if not stream:
                    near_frames(movie[:len(examples)], data["sample"][arm, :, expert])
                if key != "Discs" and not stream:
                    np.testing.assert_array_equal(glyphs(movie), data["guesses"][arm, rows, expert])


def compare_parent(parent, key, data, choice):
    name = key if key == "Discs" else key[0]
    with np.load(parent/"routes.npz") as f:
        np.testing.assert_array_equal(choice, f[name], strict=True)
    with np.load(parent/f"{name}.npz") as f:
        np.testing.assert_array_equal(data["copies"], f["copies"])
        np.testing.assert_allclose(data["loss"], f["loss"], atol=1e-6, rtol=1e-5)
        near_frames(data["pixels"][:2], f["pixels"][:2])
        if name != "Discs":
            np.testing.assert_array_equal(data["guesses"][:2], f["guesses"][:2])


def letter_counts(duration, trials, rows):
    """The +7 target can be zero, one or two changes away depending on the phase."""
    (a, ta), (d, td) = trials
    different = (ta[:, 6] != td[:, 6]).reshape(duration, 128, 16)
    denominators = different.sum((1, 2))
    for j, row in enumerate(rows):
        result = row[str(duration)]
        for key, hits in (("A", a[j]), ("D", d[j])):
            totals = hits.sum((0, 2))
            require(result[key] == dict(total=duration*128*16, correct=int(totals[6]),
                                        horizons=totals.tolist()), "Wrong per-horizon totals")
        joint = (a[j, :, 6] & d[j, :, 6]).reshape(different.shape) & different
        require(result["joint"] == dict(total=int(different.sum()), correct=int(joint.sum()),
                                        by_age=joint.sum((1, 2)).tolist(),
                                        denominators=denominators.tolist()), "Wrong conflict scores")
        mean = 50*(a[j].mean() + d[j].mean())
        require(abs(mean-result["mean"]) < 1e-10, "Wrong eight-horizon mean")


def stream_counts(data, choice, targets, actions, routes):
    """Each board and age starts independently. Subsequent choices use only completed errors."""
    images = data["pixels"].reshape(4, 7, 512, 2, 64, 64)
    costs = np.empty((4, 7, 512, 2), np.int64)
    goal = pixels(targets)
    for i, group in enumerate(images):
        delta = group.astype(np.int32) - goal[:, None]
        costs[i] = (delta**2).sum((-2, -1))
    path = follow(choice.reshape(7, 512)[:, 0], costs)
    np.testing.assert_array_equal(path.reshape(4, -1), routes, strict=True)
    misses = (glyphs(images) != IDS[targets][:, None]).sum(-1)

    def count(index):
        return np.take_along_axis(misses, index[..., None], axis=3).sum((2, 3))

    return np.stack([count(path), count(actions[None, None])], axis=1)


def decisions(rows):
    """Use integer counts for point thresholds and accept only both transfer durations."""
    familiar, transfer = {}, {}
    for i in (2, 3):
        row = rows[i]
        good = True
        for ref in rows[:i-1]:
            gain = np.subtract(row["7"]["joint"]["by_age"], ref["7"]["joint"]["by_age"])
            food = row["Discs"]["food"]["hits"] - ref["Discs"]["food"]["hits"]
            good &= (gain[0]*100 >= 30*1907 and gain[1:].sum()*100 >= -11442 and
                     abs(food)*100 <= 2048 and row["Stream"]["misses"] < ref["Stream"]["misses"]
                     and row["7"]["mean"] > ref["7"]["mean"])
        familiar[METHODS[i]] = bool(good)
        for d in ("5", "9"):
            delta = row[d]["joint"]["correct"] - rows[0][d]["joint"]["correct"]
            good &= (row[d]["mean"] - rows[0][d]["mean"] >= 5 and
                     100*delta >= -rows[0][d]["joint"]["total"])
        transfer[METHODS[i]] = bool(good)
    return familiar, transfer


def check(out, source, vision, parent, crossing):
    torch.use_deterministic_algorithms(True)
    model = F.initial(vision)
    for t, digest in DIGESTS.items():
        with (source/"Reduced"/f"{t}.pt").open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == digest, "Wrong predictor")
    summary = json.loads((out/"summary.json").read_text())
    rows = [summary["results"][method] for method in METHODS]
    with np.load(out/"routes.npz") as f:
        routes = dict(f)

    def inspect(key, history):
        with np.load(out/(key+".npz")) as f:
            data = dict(f)
        choice = validate(history, data)
        require(summary["detected"][key] == int(np.count_nonzero(data["period"])),
                "Wrong regularity count")
        if not key.startswith("Stream"):
            np.testing.assert_array_equal(routes[key], choice, strict=True)
        if key in ("A7", "D7", "Discs"):
            compare_parent(parent, key, data, choice)
        replay(model, source, key, history, data)
        print(key, "timing and 64 CPU histories verified", flush=True)
        return data, choice

    for d in (5, 7, 9):
        trials = []
        for name in ("A", "D"):
            history, truth = board_clips(name, d)
            data, choice = inspect(name+str(d), history)
            guess = data["guesses"][:, np.arange(len(choice)), choice]
            trials.append((guess == truth, truth))
        letter_counts(d, trials, rows)
    previous = json.loads((parent/"summary.json").read_text())["results"]
    for method in METHODS[:2]:
        old, now = previous[method], summary["results"][method]
        require(all(old[w] == now["7"][w] for w in ("A", "D")) and
                old["Discs"] == now["Discs"] and
                all(now["7"]["joint"][k] == v for k, v in old["joint"].items()),
                "vm-00283 references changed")
    blocks = []
    for recording in cross.recordings():
        e, s = recording.regular()
        blocks.append(recording.frames[e[:, None], s[:, None]+np.arange(-23, 1)])
    data, choice = inspect("Discs", np.concatenate(blocks))
    for i, row in enumerate(rows):
        cross.check_metric(data["pixels"][i, np.arange(len(choice)), choice], row["Discs"])

    with np.load(crossing/"rapid_short.npz") as f:
        actions, index = f["actual"][1], f["index"][1]
        require(f["base"][1, 0] == 1 and actions.shape == (512,), "Wrong opening")
    totals = np.zeros((4, 2, 7), np.int64)
    with np.load(crossing/"cache.npz") as f:
        boards = f["boards"][index]
    for b in range(4):
        key = f"Stream{b}"
        history, goals = continuous(actions, b)
        np.testing.assert_array_equal(boards[b], history.reshape(7, 512, 24, 16)[3, :, -1])
        data, choice = inspect(key, history)
        totals += stream_counts(data, choice, goals, actions, routes[key])
    for row, (auto, ideal) in zip(rows, totals, strict=True):
        require(row["Stream"] == dict(misses=int(auto.sum()), by_age=auto.tolist(),
                                      informed=ideal.tolist()), "Wrong continuous totals")
    require(decisions(rows) == (summary["familiar"], summary["transfer"]), "Wrong decisions")
    print("Verified all routes, transferred letter guesses, conflict masks, metrics and decisions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "source", "vision", "parent", "crossing"):
        parser.add_argument("--"+key, type=Path, required=True)
    check(**vars(parser.parse_args()))
