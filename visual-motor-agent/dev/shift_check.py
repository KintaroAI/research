"""CPU verification of rotating-page training and open comparisons.

Rebuild rotations and all answers without the training or scoring functions.
Compare every glyph, direct classification and reported count. Replay samples
from every saved checkpoint and verify continuation of the optimizer state.
Only --pixels writes a file, the new Symbols comparison in the output folder.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

import folio_check as F
from folio_check import require


LETTERS = "abcdefghijklmnop"
IDS = np.array([F.ALPHABET.index(x) for x in LETTERS], dtype=np.uint8)
AGES = tuple(range(7))
SIGNS = {"right": 1, "left": -1}
SAMPLE = (32*np.arange(4)[:, None] + [0, 17]).ravel()
RETURN_SAVES = (*F.SAVES, 50000, 54000)


def rotate(board, offsets):
    """Entry j after a positive shift by s was at (j-s) modulo 16."""
    indices = (np.arange(16)-np.asarray(offsets)[..., None]) % 16
    return np.take(board, indices, axis=-1)


def episode(number, sign):
    start = np.random.default_rng([241, 1, number]).permutation(16).astype(np.uint8)
    return rotate(start, np.repeat(sign*np.arange(72), 7)[:500])


def grids():
    result = []
    for key in (1001, 3001, 3002, 3003):
        rng = np.random.default_rng([241, 2, key])
        result.extend(rng.permutation(16) for _ in range(32))
    return np.array(result, np.uint8)


def exam(direction):
    """Build full held-out movies, with index 23 at the final observed tick."""
    last = grids()
    sign = SIGNS[direction]
    # Start at a page boundary five rotations before the last observed board.
    pages = rotate(last, sign*np.arange(-5, 3))
    repeated = np.repeat(pages, 7, axis=1)
    clips = np.stack([repeated[:, 12+age:44+age] for age in AGES])
    require(np.all(clips[:, :, 23] == last), "Misaligned visible board")
    return clips[:, :, :24], clips[:, :, 24:], last, pages[:, 6], pages[:, 4]


def pixels(ids):
    """Map the board's local letter indices to the same screen grid as the renderer."""
    glyphs = F.LETTERS[IDS[ids]]
    height, width = glyphs.shape[-2:]
    tiles = glyphs.reshape(*ids.shape[:-1], 4, 4, height, width)
    return tiles.swapaxes(-3, -2).reshape(*ids.shape[:-1], 64, 64)


def training(folder, continuing):
    """One 500-tick episode per board and 469 legal starts within that episode."""
    with np.load(folder / "training.npz", allow_pickle=False) as f:
        starts, losses, hashes = f["starts"], f["losses"], f["sha256"]
    size = 108 if continuing else 96
    saves = RETURN_SAVES if continuing else F.SAVES
    expected = (np.arange(size)[:, None]*500 + np.arange(469)).ravel()
    np.testing.assert_array_equal(starts, expected, strict=True)
    require(losses.shape == (size*469, 2) and losses.dtype == np.float32
            and np.isfinite(losses).all() and (losses >= 0).all(), "Invalid losses")
    require(hashes.shape == (size, 32) and hashes.dtype == np.uint8, "Invalid training digests")
    stream = hashlib.sha256()
    prefixes, probes = {0: stream.hexdigest()}, {}
    for i, expected in enumerate(hashes):
        values = episode(i+96 if continuing else i, -1 if continuing and i < 96 else 1)
        require(hashlib.sha256(values).digest() == expected.tobytes(), f"Changed training board {i}")
        stream.update(values)
        if i*500 in saves:
            probes[i*500] = values[:32].copy(), losses[469*i]
        if (i+1)*500 in saves:
            prefixes[(i+1)*500] = stream.hexdigest()
    return prefixes, probes


def checkpoint(folder, mode, tick, prior, prefix, previous):
    d = F.load(folder / f"{tick}.pt")
    weights, moments = d.pop("weights"), d.pop("moments")
    expected = dict(mode=mode, tick=tick, seed=1, base_sha256=F.SHA256,
                    updates=prior+469*(tick//500), input_sha256=prefix)
    require(d == expected, f"Wrong clock, model or input prefix at {tick}")
    require(weights.shape == (F.PARAMETERS,) and moments.shape == (2, F.PARAMETERS)
            and weights.dtype == moments.dtype == torch.float32
            and torch.isfinite(weights).all() and torch.isfinite(moments).all()
            and (moments[1] >= 0).all(), f"Invalid optimizer snapshot at {tick}")
    hashes = tuple(F.digest(x.numpy()) for x in (weights, *moments))
    if tick:
        require(moments.ne(0).any(1).all()
                and all(old != new for old, new in zip(previous, hashes, strict=True)),
                f"Predictor or moments did not advance at {tick}")
    elif prior:
        require(hashes == previous, "Initial state differs from the parent predictor or its moments")
    else:
        require(hashes[0] == F.INITIAL and not moments.any(), "Wrong fresh initialization")
    return weights, hashes


def run(folder, model, parent=None):
    """Validate the training trace and every checkpoint, including the immediate parent."""
    continuing = parent is not None
    saves = RETURN_SAVES if continuing else F.SAVES
    tests = ["right", "left"] if continuing else ["right"]
    prior = 45024 if continuing else 0
    info = json.loads((folder / "info.json").read_text())
    mode = info["mode"]
    require(mode in ("Pixels", "Symbols"), "Unknown input format")
    previous = None
    if continuing:
        source, _, _, previous = run(parent / "Run", model)
        require(source == mode, "Different continuation and parent formats")
    expected = dict(seed=1, prior_updates=prior, saves=list(saves), tests=tests, base_sha256=F.SHA256,
                    lr=3.e-5, model=model.cfg,
                    initial_sha256=previous[0] if continuing else F.INITIAL)
    for k, v in expected.items():
        require(info[k] == v, f"Wrong training metadata for {k}")
    prefixes, probes = training(folder, continuing)
    for tick in saves:
        weights, previous = checkpoint(folder, mode, tick, prior, prefixes[tick], previous)
        if tick in probes:
            torch.nn.utils.vector_to_parameters(weights, model.predictor.parameters())
            loss_probe(model, mode, *probes[tick])
    print(folder, mode, "verified through", saves[-1], "ticks and", prior+saves[-1]//500*469, "steps", flush=True)
    return mode, saves, tests, previous


def encode(boards):
    """Pack four ordered one-hot vectors into the channel axis at each cell."""
    n, ticks, _ = boards.shape
    letters = torch.eye(16)[torch.from_numpy(boards.astype(np.int64))]
    grouped = letters.reshape(n, ticks//4, 4, 4, 4, 16)
    return grouped.permute(0, 1, 2, 5, 3, 4).reshape(n, ticks//4, 64, 4, 4)


def decode(codes):
    """Render affine combinations of glyphs without clamping the training signal."""
    n, clips = codes.shape[:2]
    groups = codes.reshape(n, clips, 4, 16, 4, 4)
    scores = groups.permute(0, 1, 2, 4, 5, 3).reshape(n, clips*4, 16, 16)
    templates = torch.from_numpy(F.LETTERS[IDS]).float()/255.
    average = templates.mean(0)
    tiles = average + torch.einsum("btij,jyx->btiyx", scores, templates-average)
    video = tiles.reshape(n, clips*4, 4, 4, 16, 16).transpose(3, 4).reshape(n, clips*4, 64, 64)
    return video, scores


@torch.inference_mode()
def loss_probe(model, mode, ids, expected):
    if mode == "Pixels":
        F.loss_probe(model, pixels(ids), expected)
        return
    past, target = encode(ids[None, :24]), encode(ids[None, 24:])
    predicted = past[:, -1:] + model.predictor.ahead_block(past)
    video, _ = decode(predicted)
    code = torch.mean((target-predicted)**2)
    visible = torch.mean((video-torch.from_numpy(pixels(ids[None, 24:]))/255.)**2)
    np.testing.assert_allclose([code.item(), visible.item()], expected, rtol=.005, atol=2.e-7)


@torch.inference_mode()
def replay(model, starts, images, direct, optical):
    """One short independent replay per age, with two shuffles from each recording."""
    error = []
    for age in AGES:
        boards = starts[age, SAMPLE]
        latent = model.codes(torch.from_numpy(pixels(boards))) if direct is None else encode(boards)
        if not optical:
            latent = latent[:, -1:] + model.predictor.ahead_block(latent)
        if direct is None:
            rendered = model.paint(latent)
        else:
            rendered, scores = decode(latent)
            chosen = torch.from_numpy(direct[age, SAMPLE])[..., None]
            discrepancy = scores.amax(-1) - scores.gather(-1, chosen).squeeze(-1)
            require(discrepancy.max() < 1.e-4, f"Inconsistent direct answers at age {age}")
        video = (rendered*255.).round().clamp(0, 255).byte().numpy()
        difference = video.astype(np.float64)-images[age, SAMPLE]
        error.append(float(np.sqrt(np.mean(difference**2))))
    require(max(error) < (.25 if optical else 1.), f"Sampled CPU replay RMSE by age {error}")
    return max(error)


def archive(path, mode, model, inputs, optical):
    with np.load(path, allow_pickle=False) as f:
        fields = {"pixels", "direct"} if mode == "Symbols" else {"pixels"}
        require(set(f.files) == fields, f"Unexpected arrays in {path}")
        images = f["pixels"]
        require(images.shape == (7, 128, 8, 64, 64) and images.dtype == np.uint8, f"Bad frames in {path}")
        direct = f["direct"] if mode == "Symbols" else None
    answers = {}
    if direct is not None:
        require(direct.shape == (7, 128, 8, 16) and direct.dtype == np.int64
                and direct.min() >= 0 and direct.max() < 16, f"Invalid direct IDs in {path}")
        if optical:
            np.testing.assert_array_equal(direct, inputs)
            np.testing.assert_array_equal(images, pixels(inputs), strict=True)
        answers["direct"] = IDS[direct], None
    cells = np.broadcast_to(np.arange(16), (7*128, 8, 16))
    predictions = F.read_pixels(images.reshape(-1, 8, 64, 64), cells)
    answers["external"] = tuple(a.reshape(7, 128, 8, 16) for a in predictions)
    error = replay(model, inputs, images, direct, optical)
    print(path.name, "verified all pages, largest sampled replay RMSE", round(error, 5), flush=True)
    return answers


def counts(truth, guess, clear, last, opposite):
    hits = truth == guess
    complete = hits.sum(-1) == 16
    row = dict(total=hits.size, correct=int(hits.sum()), frame_total=complete.size,
               frame_correct=int(complete.sum()), previous=int((guess == last).sum()),
               opposite=int((guess == opposite).sum()))
    if clear is not None:
        readable = clear.sum(-1) == 16
        row.update(clear=int(clear.sum()), clear_correct=int((clear & hits).sum()),
                   blank=int((guess == F.BLANK).sum()), frame_clear=int(readable.sum()),
                   frame_clear_correct=int((readable & complete).sum()))
    return row


def delta(before, after):
    """Two bits encode each saved answer's +7 result before and after training."""
    bins = np.bincount((2*before+after).ravel(), minlength=4)
    return dict(zip(("neither", "gained", "lost", "both"), bins.tolist()))


def summary(targets, last, opposite, answers, initial=None):
    """Count every age independently. Pooled counts must equal their exact sum."""
    pooled = {}
    for age in AGES:
        row = {}
        for name, i in (("plus7", 6), ("plus1", 0), ("onset", 6-age)):
            row[name] = {}
            for kind, (ids, flags) in answers.items():
                clear = None if flags is None else flags[age, :, i]
                row[name][kind] = counts(targets[age, :, i], ids[age, :, i], clear, last, opposite)
        if initial is not None:
            y = targets[age, :, 6]
            row["paired"] = {kind: delta(initial[kind][age] == y, ids[age, :, 6] == y)
                             for kind, (ids, _) in answers.items()}
        for name, parts in row.items():
            group = pooled.setdefault(name, {})
            for kind, values in parts.items():
                totals = group.setdefault(kind, {})
                for field, count in values.items():
                    totals[field] = totals.get(field, 0)+count
        pooled.setdefault("ages", {})[str(age)] = row
    return pooled


def distinct(boards):
    """A cyclic permutation has the same minimum byte string over all 16 starts."""
    unique = set()
    for page in boards:
        require(np.array_equal(np.sort(page), np.arange(16)), "Expected one of each letter")
        ring = page.astype(np.uint8).tobytes()*2
        key = min(ring[i:i+16] for i in range(16))
        require(key not in unique, "Duplicate page up to rotation")
        unique.add(key)


def same_parent(folder, parent):
    """An unchanged starting model must reproduce all rightward forecasts exactly."""
    with np.load(folder / "right_forecast_0.npz", allow_pickle=False) as child, \
            np.load(parent / "Run" / "right_forecast_48000.npz", allow_pickle=False) as old:
        require(set(old.files) == set(child.files), "Changed forecast fields")
        for key in old.files:
            np.testing.assert_array_equal(child[key], old[key], strict=True, err_msg="Changed parent prediction")


def verify_test(folder, mode, direction, saves, model, expected):
    past, future, current, correct, opposite = exam(direction)
    targets, last, reverse = IDS[future], IDS[current], IDS[opposite]
    rules = dict(copy=last, correct=IDS[correct], opposite=reverse)
    require(set(expected) == {*rules, "optical", *(f"forecast_{s}" for s in saves)}, "Missing sources")
    for name, control in rules.items():
        guess = np.broadcast_to(control[None, :, None, :], targets.shape)
        computed = summary(targets, last, reverse, dict(external=(guess, np.ones_like(guess, bool))))
        require(computed == expected[name], f"Wrong {direction} control {name}")
    initial, masks = None, {}
    for step in (None, *saves):
        optical = step is None
        name = "optical" if optical else f"forecast_{step}"
        if not optical:
            state = F.load(folder / f"{step}.pt")
            torch.nn.utils.vector_to_parameters(state["weights"], model.predictor.parameters())
        path = folder / f"{direction}_{name}.npz"
        answers = archive(path, mode, model, future if optical else past, optical)
        if step == 0:
            initial = {key: ids[:, :, 6].copy() for key, (ids, _) in answers.items()}
        if not optical:
            external, clear = answers["external"]
            hit = external[:, :, 6] == targets[:, :, 6]
            masks[step] = hit, hit & clear[:, :, 6]
        computed = summary(targets, last, reverse, answers, initial)
        require(computed == expected[name], f"Wrong {direction} counts for {name}")
    return masks


def acquired(rows):
    """Both primary margins use unrounded integer counts over the very same cells."""
    before = rows["forecast_0"]["plus7"]["external"]
    after = rows["forecast_48000"]["plus7"]["external"]
    n = after["total"]
    copy = rows["copy"]["plus7"]["external"]["correct"]
    reference = max(before["correct"], copy, n//16)
    return (100*(after["correct"]-reference) >= 10*n
            and 100*(after["clear_correct"]-before["clear_correct"]) >= 2*n)


def matched(pixel_masks, symbol_masks):
    def split(a, b):
        pair = delta(a, b)
        return dict(both=pair["both"], pixels_only=pair["lost"], symbols_only=pair["gained"],
                    neither=pair["neither"])

    def row(idx):
        exact, clear = [x[idx] for x in pixel_masks]
        other, readable = [x[idx] for x in symbol_masks]
        return dict(total=exact.size, frame_total=exact.size//16, correct=split(exact, other),
                    clear_correct=split(clear, readable), frame_correct=split(exact.all(-1), other.all(-1)),
                    frame_clear_correct=split(clear.all(-1), readable.all(-1)))

    return dict(**row(slice(None)), ages={str(i): row(i) for i in AGES})


def advantage(final):
    """Positive margins favor Symbols. Require two points on both primary outcomes."""
    gaps = [final[key]["symbols_only"]-final[key]["pixels_only"] for key in ("correct", "clear_correct")]
    if 100*min(gaps) >= 2*final["total"]:
        return "Symbols"
    if 100*max(gaps) <= -2*final["total"]:
        return "Pixels"
    return None


def comparison(path, first, second, passed):
    results = {str(t): matched(first[t], second[t]) for t in F.SAVES}
    expected = dict(test="right", horizon=7, saves=list(F.SAVES), acquired=passed,
                    advantage=advantage(results["48000"]), results=results)
    if not path.exists():
        with NamedTemporaryFile(dir=path.parent, prefix="comparison.") as f:
            f.write((json.dumps(expected, indent=2, allow_nan=False)+"\n").encode())
            f.flush()
            os.link(f.name, path)
    require(json.loads(path.read_text()) == expected, "Existing paired comparison does not match raw pixels")
    print("Paired external +7 accuracy and clarity advantage", expected["advantage"], flush=True)


def audit_run(out, model, parent=None):
    folder = out / "Run"
    mode, saves, tests, _ = run(folder, model, parent)
    if parent is not None:
        same_parent(folder, parent)
    report = json.loads((out / "summary.json").read_text())
    results = report.pop("results")
    require(report == dict(mode=mode, saves=list(saves), tests=tests, letters=LETTERS, uniform_rate=1/16)
            and set(results) == set(tests), "Check summary metadata")
    masks = {}
    for direction in tests:
        masks[direction] = verify_test(folder, mode, direction, saves, model, results[direction])
    learning = tests[-1]
    passed = acquired(results[learning])
    print(mode, learning, "acquired at 48k", passed, flush=True)
    return mode, masks["right"], passed


def check(out, vision, parent=None, pixels=None):
    distinct([episode(i, 1)[0] for i in range(204)] + list(grids()))
    model = F.initial(vision)
    mode, current, acquired_now = audit_run(out, model, parent)
    if pixels is not None:
        require(mode == "Symbols" and parent is None, "Cross-interface check requires a fresh Symbols run")
        previous, reference, acquired_old = audit_run(pixels, model)
        require(previous == "Pixels", "Expected original Pixels run")
        comparison(out / "comparison.json", reference, current, dict(Pixels=acquired_old, Symbols=acquired_now))
    print("Verified all rotation classes, clocks, optimizer states, training inputs, sampled predictions, "
          "open forecasts, controls and paired counts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision"):
        parser.add_argument("--"+name, type=Path, required=True)
    previous = parser.add_mutually_exclusive_group()
    previous.add_argument("--parent", type=Path)
    previous.add_argument("--pixels", type=Path)
    torch.set_num_threads(2)
    check(**vars(parser.parse_args()))
