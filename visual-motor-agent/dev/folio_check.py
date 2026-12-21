"""Task 00239. Read-only CPU audit of Char and Page training and open forecasts.

Independently reconstruct every training frame and paired evaluation example.
Read every predicted target directly from pixels. Replay sampled predictions
and the first loss after each nonfinal save from the archived model weights.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import latent_wm as L
from shared_vision import SHA256
from world.printed_glyphs import ALPHABET, BACKGROUND, INK, glyphs
from world.printed_world import CORPUS_SHA256


ARMS = {"Char": 1, "Page": 16}
OPEN = (1001, 3001, 3002, 3003)
SAVES = (0, 3000, 12000, 24000, 48000)
HORIZONS = (1, 2, 4, 8, 16, 32)
PARAMETERS = 2699200
INITIAL = "734f19325d402c2a6bc1d1a17ceca28f94b48b0d74c0251db88611cf6acc4efa"
BLANK = len(ALPHABET)
LETTERS = np.concatenate([glyphs(16), np.full((1, 16, 16), BACKGROUND, np.uint8)])
STROKES = (LETTERS.reshape(-1, 256) == INK).astype(np.int32)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(np.ascontiguousarray(data)).hexdigest()


def corpus_ids(path):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == CORPUS_SHA256, "Unexpected Tiny Shakespeare input")
    lookup = {ord(ch): i for i, ch in enumerate(ALPHABET)}
    encoded = np.fromiter((lookup[b] for b in raw), np.uint8, count=len(raw))
    cut = len(raw)*9//10
    return encoded[:cut], encoded[cut:]


def render(text, last, phase):
    """Draw each tile from the latest readable index, leaving later positions blank."""
    last, phase = np.broadcast_arrays(last, phase)
    require((last >= phase).all() and (last < len(text)).all(), "Character index outside split")
    result = np.empty((*last.shape, 64, 64), np.uint8)
    for pos in range(16):
        y, x = divmod(pos, 4)
        idx = last - np.maximum(phase-pos, 0)
        letter = np.where(pos <= phase, text[idx], BLANK)
        result[..., 16*y:16*y+16, 16*x:16*x+16] = LETTERS[letter]
    return result


def episode(train, arm, k):
    """Reset the display at the episode boundary, never the source-text cursor."""
    width = ARMS[arm]
    t = np.arange(500)
    last = 200000 + (500*k+t+1)*width - 1
    return render(train, last, t % 16 if width == 1 else 15)


def positions():
    """Paired validation starts, four open recordings with 16 passages apiece."""
    passages = np.concatenate([1600*(np.arange(16).repeat(8)*4+i) for i in range(len(OPEN))])
    shift = np.tile(37*np.arange(128) % 384, len(OPEN))
    return passages+384+shift, 23+shift


def exam(val, arm):
    """Produce histories, true future frames, target cells, target IDs and last observed IDs."""
    first, origin = positions()
    width = ARMS[arm]
    relative = np.arange(-24, 32)
    last = first[:, None] + (relative+1)*width-1
    phase = (origin[:, None]+relative+1) % 16 if width == 1 else 15
    frames = render(val, last, phase)
    truth = val[first[:, None] + np.arange(32*width)].reshape(len(first), 32, width)
    cells = phase[:, 24:, None] if width == 1 else np.broadcast_to(np.arange(16), truth.shape)
    return frames[:, :24], frames[:, 24:], cells, truth, val[first-1]


def chains(train):
    """One transition per unseen symbol, never conditioning on a future answer."""
    count = np.bincount(train, minlength=BLANK)
    pairs = np.zeros((BLANK, BLANK), np.float64)
    np.add.at(pairs, (train[:-1], train[1:]), 1)
    pairs[~pairs.any(1)] = count
    transition = pairs / pairs.sum(1)[:, None]
    dist = np.eye(BLANK)
    choices = np.empty((BLANK, 512), np.uint8)
    for j in range(512):
        dist = dist @ transition
        choices[:, j] = dist.argmax(1)
    return count.argmax(), choices


def identify(tiles):
    """Exact integer template SSE via the replacement cost of each ink stroke."""
    values = tiles.reshape(-1, 256).astype(np.int32)
    paper = (values-BACKGROUND)**2
    delta = (values-INK)**2-paper
    costs = np.einsum("bi,ci->bc", delta, STROKES) + paper.sum(1)[:, None]
    nearest = costs.min(1)
    answer = costs.argmin(1).astype(np.uint8)
    answer[(costs == nearest[:, None]).sum(1) != 1] = BLANK
    clear = (answer != BLANK) & (25*nearest <= (16*(INK-BACKGROUND))**2)
    return answer.reshape(tiles.shape[:-2]), clear.reshape(tiles.shape[:-2])


def read_pixels(images, cells):
    """The target is one newly revealed cell or all 16 cells of a new page."""
    n, length, width = cells.shape
    require(images.dtype == np.uint8 and images.shape == (n, length, 64, 64), "Bad forecast frames")
    ids, clear = np.empty(cells.shape, np.uint8), np.empty(cells.shape, bool)
    for start in range(0, n, 16):
        rows = slice(start, start+16)
        frames = images[rows].reshape(-1, 4, 16, 4, 16)
        y, x = divmod(cells[rows].reshape(-1, width), 4)
        tiles = frames[np.arange(len(y))[:, None], y, :, x, :]
        guessed, legible = identify(tiles)
        ids[rows] = guessed.reshape(-1, length, width)
        clear[rows] = legible.reshape(-1, length, width)
    return ids, clear


def counts(truth, answer, clear, frames):
    hit = answer == truth
    ink = (truth != ALPHABET.index(" ")) & (truth != ALPHABET.index("\n"))
    masks = dict(correct=hit, clear_correct=clear & hit, nonspace=ink, nonspace_correct=ink & hit,
                 nonspace_clear_correct=ink & hit & clear, blank=answer == BLANK, clear=clear)
    out = dict(total=truth.size, **{key: int(x.sum()) for key, x in masks.items()})
    if frames:
        out["frame_total"] = truth.size//truth.shape[-1]
        for name in ("correct", "clear", "clear_correct"):
            out["frame_"+name] = int(masks[name].all(-1).sum())
    return out


def scores(truth, answer, clear):
    require(truth.shape == answer.shape == clear.shape, "Mismatched target masks")
    characters, frames = {}, {}
    width = truth.shape[-1]
    arrays = (truth, answer, clear)
    for h in HORIZONS:
        t, slot = divmod(h-1, width)
        characters[str(h)] = counts(*(x[:, t, slot] for x in arrays), False)
        frames[str(h)] = counts(*(x[:, h-1] for x in arrays), True)
    for n in (8, 16, 32):
        t, slot = divmod(np.arange(n), width)
        characters[f"first_{n}"] = counts(*(x[:, t, slot] for x in arrays), False)
    frames["first_8"] = counts(*(x[:, :8] for x in arrays), True)
    return dict(characters=characters, frames=frames)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def initial(vision):
    path = vision / "vision_80000.pt"
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == SHA256, "Unexpected visual weights")
    data = load(path)
    cfg = data["model"]
    require((data["tick"], cfg["clip"], cfg["window"], cfg["block"]) == (80000, 4, 32, 8),
            "Wrong visual interface")
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(23301).get_state())
        model = L.Model(cfg).eval().requires_grad_(False)
    expected = {key for key in model.state_dict() if not key.startswith("predictor.")}
    require(data["state"].keys() == expected, "Expected exactly the frozen visual parameters")
    model.load_state_dict(data["state"], strict=False)
    weights = torch.nn.utils.parameters_to_vector(model.predictor.parameters())
    require(weights.numel() == PARAMETERS and digest(weights.numpy()) == INITIAL, "Wrong predictor draw")
    return model


def training(folder, train, model, history_hash):
    """Rebuild all 96 contiguous training episodes and every valid within-episode start."""
    arm = folder.name
    info = json.loads((folder / "info.json").read_text())
    expected = dict(arm=arm, seed=1, width=ARMS[arm], offset=200000, frames=48000,
                    base_sha256=SHA256, initial_sha256=INITIAL, history_sha256=history_hash,
                    lr=3e-5, model=model.cfg, parameters=PARAMETERS, saves=list(SAVES))
    for key, value in expected.items():
        require(info[key] == value, f"{arm} training metadata: {key}")
    with np.load(folder / "training.npz", allow_pickle=False) as f:
        starts, losses, hashes = f["starts"], f["losses"], f["sha256"]
    expected = (np.arange(96)[:, None]*500 + np.arange(469)).ravel()
    np.testing.assert_array_equal(starts, expected, strict=True)
    require(losses.dtype == np.float32 and losses.shape == (45024, 2)
            and np.isfinite(losses).all() and (losses >= 0).all(), "Invalid training losses")
    require(hashes.dtype == np.uint8 and hashes.shape == (96, 32), "Invalid training digests")
    stream = hashlib.sha256()
    prefixes, probes = {0: stream.hexdigest()}, {}
    for k, raw in enumerate(hashes):
        frames = episode(train, arm, k)
        require(hashlib.sha256(frames).digest() == raw.tobytes(), f"{arm} changed episode {k}")
        stream.update(frames)
        if 500*k in SAVES:
            probes[500*k] = frames[:32].copy(), losses[469*k]
        if 500*(k+1) in SAVES:
            prefixes[500*(k+1)] = stream.hexdigest()
    return prefixes, probes


def checkpoint(folder, tick, prefix, previous):
    """The stored update count is the optimizer clock. Verify zero and nonzero moments."""
    record = load(folder / f"{tick}.pt")
    weights, moments = record.pop("weights"), record.pop("moments")
    expected = dict(arm=folder.name, seed=1, tick=tick, base_sha256=SHA256,
                    updates=tick//500*469, input_sha256=prefix)
    require(record == expected, f"{folder.name} input prefix or clock at {tick}")
    require(weights.shape == (PARAMETERS,) and moments.shape == (2, PARAMETERS)
            and weights.dtype == moments.dtype == torch.float32
            and torch.isfinite(weights).all() and torch.isfinite(moments).all()
            and (moments[1] >= 0).all(), "Invalid weights or moments")
    fingerprints = [digest(x.numpy()) for x in (weights, *moments)]
    if tick == 0:
        require(fingerprints[0] == INITIAL and not moments.any(), "Wrong initialization")
    else:
        require(moments.ne(0).any(1).all() and all(a != b for a, b in zip(previous, fingerprints, strict=True)),
                "Weights and both moments should change between saved updates")
    return weights, fingerprints


@torch.inference_mode()
def loss_probe(model, window, expected):
    """No backward pass. Probe the next online loss before these weights change again."""
    x = torch.from_numpy(window[None])
    history = model.codes(x[:, :24])
    forecast = history[:, -1:] + model.predictor.ahead_block(history)
    code = torch.mean((model.codes(x[:, 24:]) - forecast)**2)
    pixels = torch.mean((model.paint(forecast) - x[:, 24:]/255.)**2)
    np.testing.assert_allclose([code.item(), pixels.item()], expected, rtol=.005, atol=2.e-7)


@torch.inference_mode()
def replay(model, inputs, images, optical):
    """Replay 16 origins across four recordings. Only the optical arm receives true futures."""
    rows = (128*np.arange(4)[:, None] + [0, 37, 82, 127]).ravel()
    x = torch.from_numpy(inputs[rows])
    if optical:
        replayed = (model.paint(model.codes(x))*255).round().clamp(0, 255).byte()
    else:
        replayed = model.dream(x, 32)
    # Roundoff may cross a byte boundary when CPU and GPU use different kernels.
    difference = np.abs(images[rows].astype(np.int16) - replayed.numpy())
    # Optical clips show one-level rounding. In a forecast, arithmetic differences
    # can accumulate over four autoregressive blocks. Bound each block separately.
    rms = np.sqrt(np.square(difference.astype(np.float64)).reshape(len(rows), 4, -1).mean((0, 2)))
    require(rms.max() < (.25 if optical else 1.), f"Disagreement on sampled pixel replay: {rms}")
    return int(difference.max()), float(rms.max())


def readings(folder, name, ids, clear, truth):
    for suffix, values in (("ids", ids), ("clear", clear)):
        path = folder / f"{name}_{suffix}.npy"
        np.testing.assert_array_equal(np.load(path, allow_pickle=False), values, strict=True, err_msg=str(path))
    return scores(truth, ids, clear)


def audit_arm(folder, model, train, val, baselines, optical_only):
    arm = folder.name
    observed, future, cells, truth, last = exam(val, arm)
    hashes = dict(history_sha256=digest(observed), future_sha256=digest(future))
    require(json.loads((folder / "exam.json").read_text()) == hashes, f"{arm} changed exam")
    frequency, choices = baselines
    repeated = np.broadcast_to(observed[:, -1:], future.shape)
    copy, clear = read_pixels(repeated, cells)
    require(np.array_equal(clear, copy != BLANK), "Bad copy reference")
    exact = np.ones_like(clear)
    modes = choices[last, :32*ARMS[arm]].reshape(truth.shape)
    output = dict(copy=readings(folder, "copy", copy, clear, truth),
                  frequency=readings(folder, "frequency", np.full_like(truth, frequency), exact, truth),
                  bigram=readings(folder, "bigram", modes, exact, truth))
    if not optical_only:
        prefixes, probes = training(folder, train, model, hashes["history_sha256"])
    previous = None
    for tick in ([None] if optical_only else [None, *SAVES]):
        optical = tick is None
        name = "optical" if optical else f"forecast_{tick}"
        if not optical:
            weights, previous = checkpoint(folder, tick, prefixes[tick], previous)
            torch.nn.utils.vector_to_parameters(weights, model.predictor.parameters())
            if tick in probes:
                loss_probe(model, *probes[tick])
        images = np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        ids, clear = read_pixels(images, cells)
        output[name] = readings(folder, name, ids, clear, truth)
        maximum, rms = replay(model, future if optical else observed, images, optical)
        if optical:
            n = int((ids == truth).sum())
            print(arm, "optical over 32 frames", n, "of", ids.size, "new characters, meets 95%",
                  100*n >= 95*ids.size)
        hits = output[name]["characters"]["first_8"]
        print(arm, name, "first 8 correct", hits["correct"], "clear correct", hits["clear_correct"],
              "of", hits["total"], "CPU replay max error", maximum, "worst block RMSE", round(rms, 5), flush=True)
    return output, truth.reshape(len(truth), -1)[:, :32].copy()


def verify_summary(path, arms, saves):
    data = json.loads(path.read_text())
    require(set(data) == {"arms", "saves"} and data["saves"] == list(saves)
            and data["arms"].keys() == ARMS.keys(), f"Bad summary header in {path}")
    for arm, controls in arms.items():
        expected = {k: v for k, v in controls.items() if saves or not k.startswith("forecast_")}
        stored = data["arms"][arm]
        require(stored.keys() == expected.keys(), f"Wrong sources for {arm}")
        for source, row in expected.items():
            require(stored[source] == row, f"Wrong counts in {path} for {arm} {source}")


def check(out, corpus, vision, optical_only=False):
    model = initial(vision)
    train, val = corpus_ids(corpus)
    baselines = chains(train)
    rows, paired = {}, None
    for arm in ARMS:
        rows[arm], first = audit_arm(out/arm, model, train, val, baselines, optical_only)
        if paired is not None:
            np.testing.assert_array_equal(first, paired, strict=True)
        paired = first
    if optical_only or (out / "optical.json").exists():
        verify_summary(out / "optical.json", rows, ())
    if not optical_only:
        verify_summary(out / "summary.json", rows, SAVES)
        print("Verified both 45,024-update traces, initialization, clocks, moments and sampled losses.")
    print("Verified paired targets, open inputs, references and every archived glyph and count.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "corpus", "vision"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--optical-only", action="store_true")
    torch.set_num_threads(2)
    check(**vars(parser.parse_args()))
