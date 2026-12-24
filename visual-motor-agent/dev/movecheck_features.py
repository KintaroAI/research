"""Task 00427. Reconstruct frozen features without Predictor.forward, ahead_block or hooks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import cursor_check as cursor
from cursor_check import require
from ratecontrol_check import manifest, verified
import shared_vision
import square_check

PARENT = "bd4d012bf9ba9e915d2ecad9d0616ba3d38f372825ebe3097d9f14e10bea0307"
LONG = (0, 6000, 100000, 100008, 100016, 100032, 100500, 110000, 200000, 300000,
        300500, 302000, 306000, 312000)
SCHEDULE = {arm: LONG for arm in ("Ordinary", "Slow", "Random", "Thirty")}
SCHEDULE["Fresh"] = LONG[2:7]
CODES = np.frombuffer(b"UDLRC?", dtype="S1")
HELD = 180


def exact(actual, expected, name):
    require(actual.shape == expected.shape and actual.dtype == expected.dtype and
            actual.tobytes() == expected.tobytes(), f"Different {name}")


def design(starts, legal):
    """Reconstruct ordered layout selection from the independent cursor audit."""
    require(legal.shape == (672, 2), "Unexpected legal board pool")
    rng = np.random.default_rng(42701)
    teachers = cursor.teacher(*legal.T)
    chosen = np.concatenate([rng.permutation(np.flatnonzero(teachers == ch))[:57]
                             for ch in CODES[:4]])
    pairs = np.vstack((starts[:HELD, :2], legal[chosen])).astype(np.int16)
    require(len(np.unique(pairs, axis=0)) == len(pairs) == 408, "Repeated probe layout")
    labels = (cursor.teacher(*pairs.T)[:, None] == CODES[:4]).argmax(1).astype(np.uint8)
    require((pairs[:, 0] != pairs[:, 1]).all() and
            np.bincount(labels[:HELD]).tolist() == [15, 15, 75, 75] and
            np.bincount(labels[HELD:]).tolist() == [57]*4, "Wrong probe balance")
    return pairs, labels


def inputs(out, parent, files):
    starts, legal = cursor.trials()
    cursor.check_layouts(starts)
    pairs, labels = design(starts, legal)
    with np.load(out/"boards.npz", allow_pickle=False) as boards:
        require(set(boards) == {"pairs", "labels"}, "Unexpected board fields")
        exact(boards["pairs"], pairs, "probe boards")
        exact(boards["labels"], labels, "probe labels")
    with np.load(verified(parent, files, "demos.npz"), allow_pickle=False) as demos:
        visits = []
        for key in ("teach", "return"):
            a, b = demos[key][:, :2].astype(int).T
            counts = np.bincount(36*a+b, minlength=1296).reshape(36, 36)[tuple(pairs.T)]
            require(not counts[:HELD].any(), f"Withheld start in {key}")
            visits.append(dict(exposed=int(np.count_nonzero(counts[HELD:])),
                               minimum=int(counts[HELD:].min())))
            if key == "teach":
                require(counts[HELD:].min() > 0, "Unfamiliar fit layout")
    table = square_check.render()
    require(hashlib.sha256(table).hexdigest() ==
            "792cad2237944e31639a001e7886947b5aee9a9829dd9c0426a20e0074369524",
            "Changed square board pixels")
    return starts, table[tuple(pairs.T)], visits


def unpack(flat):
    """Read the serialized parameters in order without constructing a network."""
    require(flat.shape == (2699200,) and flat.dtype == torch.float32, "Wrong predictor")
    offset = 0

    def take(*shape):
        nonlocal offset
        n = int(np.prod(shape))
        offset += n
        return flat[offset-n:offset].view(*shape)

    def linear(n, m):
        return take(m, n), take(m)

    def norm():
        return take(192), take(192)

    when, where, blank = take(8, 1, 192), take(1, 16, 192), take(192)
    embed, output = linear(64, 192), linear(192, 64)
    layers = [(norm(), norm(), linear(192, 576), linear(192, 192),
               linear(192, 768), linear(768, 192)) for _ in range(6)]
    last = norm()
    require(offset == len(flat), "Unparsed predictor parameters")
    return when, where, blank, embed, output, layers, last


def predict(weights, z):
    """Six past grids and two mutually visible blank grids. Sample the upper row of grid 7."""
    when, where, blank, embed, output, layers, last = weights
    n = len(z)
    require(z.shape == (n, 6, 64, 4, 4), "Expected six 4x4 grids")
    past = F.linear(z.flatten(3).transpose(2, 3), *embed)+when[:6]+where
    future = blank+when[6:]+where
    x = torch.cat((past, future.expand(n, -1, -1, -1)), dim=1).flatten(1, 2)
    # Collapse the final two times to make both future grids visible to both.
    time = (torch.arange(128, device=z.device)//16).clamp_max(6)
    visible = time[:, None] >= time[None, :]
    features = {"vision": z[:, 5].flatten(1)}
    for j, (pre, post, qkv, proj, up, down) in enumerate(layers, 1):
        maps = F.linear(F.layer_norm(x, (192,), *pre), *qkv)
        q, k, v = maps.view(n, 128, 3, 4, 48).transpose(1, 3).unbind(2)
        context = F.scaled_dot_product_attention(q, k, v, attn_mask=visible)
        x = x + F.linear(context.transpose(1, 2).reshape(n, 128, 192), *proj)
        hidden = F.linear(F.layer_norm(x, (192,), *post), *up)
        x = x + F.linear(F.gelu(hidden), *down)
        features[f"L{j}"] = x[:, 96:100].flatten(1)
    normalized = F.layer_norm(x[:, -32:], (192,), *last)
    features["Norm"] = normalized[:, :4].flatten(1)
    offsets = F.linear(normalized, *output).view(n, 2, 16, 64).transpose(2, 3)
    return features, z[:, 5:]+offsets.reshape(n, 2, 64, 4, 4)


def commands(frames):
    """Use exact 256-pixel sums for all five panel means and ties."""
    cursor.array(frames, (len(frames), 8, 64, 64), np.uint8, "forecast")
    squares = np.stack([frames[:, :4, 4:12, x:x+8] for x in range(8, 49, 10)], axis=2)
    totals = squares.sum((1, 3, 4), dtype=np.int32)
    unique = (totals == totals.max(1, keepdims=True)).sum(1) == 1
    return dict(squares=squares, pixels=totals.astype(np.float32)/256,
                native=np.where(unique, totals.argmax(1), 5).astype(np.uint8))


def extract(codec, weights, boards):
    parts = []
    for batch in torch.from_numpy(boards).split(64):
        n = len(batch)
        clips = batch[:, None].repeat(1, 24, 1, 1).to(weights[0].device)
        z = codec.eye(clips.reshape(n*6, 4, 64, 64).float()/255)
        features, forecast = predict(weights, z.reshape(n, 6, 64, 4, 4))
        images = codec.hand(forecast.reshape(n*2, 64, 4, 4)).reshape(n, 8, 64, 64)
        parts.append((features, images))
    pixels = torch.cat([frames for _, frames in parts])
    require(torch.isfinite(pixels).all().item(), "Nonfinite forecast")
    frames = (pixels*255).round().clamp(0, 255).byte().cpu().numpy()
    result = commands(frames)
    for key in parts[0][0]:
        value = torch.cat([features[key] for features, _ in parts]).cpu().numpy()
        require(np.isfinite(value).all(), f"Nonfinite {key}")
        result[key] = value
    return result, frames[:2]


def compare(path, expected):
    with np.load(path, allow_pickle=False) as saved:
        require(set(saved) == set(expected), "Different feature fields")
        for name, array in expected.items():
            exact(saved[name], array, f"{path.name} {name}")


def original(path, starts, result, examples):
    with np.load(path, allow_pickle=False) as saved:
        exact(saved["starts"], starts, "vm411 trials")
        exact(saved["squares"][:HELD, 0], result["squares"][:HELD], "vm411 square pixels")
        exact(saved["actions"][:HELD, 0], CODES[result["native"][:HELD]], "vm411 first actions")
        exact(saved["examples"][:2], np.arange(2, dtype=np.int16), "vm411 example IDs")
        exact(saved["forecasts"][:2, 0], examples, "vm411 example forecasts")


@torch.inference_mode()
def run(out, vision, parent):
    torch.use_deterministic_algorithms(True)
    files = manifest(parent, PARENT)
    starts, boards, visits = inputs(out, parent, files)
    record = json.loads((out/"capture.json").read_text())
    require(record["source"] == PARENT and record["vision"] == shared_vision.SHA256 and
            record["visits"] == visits and "3090" in record["device"] and
            record["device"] == torch.cuda.get_device_name(0) and
            record["torch"] == str(torch.__version__) and record["cuda"] == torch.version.cuda,
            "Unexpected captured inputs or environment")
    codec = shared_vision.load("cuda", folder=vision)
    require(not codec.training and not any(p.requires_grad for p in codec.parameters()),
            "Unfrozen vision")
    folder = out/"features"
    expected = {f"{arm}_{t}.npz" for arm, ticks in SCHEDULE.items() for t in ticks}
    require({p.name for p in folder.glob("*.npz")} == expected, "Different snapshot list")
    require({f"{name}.npz" for name in record["predictors"]} == expected,
            "Different set of captured predictors")
    for arm, ticks in SCHEDULE.items():
        for tick in ticks:
            path = verified(parent, files, f"{arm}/weights/{tick}.npy")
            vector = np.load(path, allow_pickle=False)
            state = json.loads(verified(parent, files, f"{arm}/state_{tick}.json").read_text())
            require(np.isfinite(vector).all() and
                    record["predictors"][f"{arm}_{tick}"] == state["sha256"] and
                    state == dict(tick=tick, steps=tick, sha256=hashlib.sha256(vector).hexdigest()),
                    "Wrong vm411 predictor state")
            result, examples = extract(codec, unpack(torch.from_numpy(vector).cuda()), boards)
            compare(folder/f"{arm}_{tick}.npz", result)
            path = verified(parent, files, f"{arm}/forecasts/{tick}.npz")
            original(path, starts, result, examples)
            print(arm, tick, "matched all 408 feature rows and 180 archived first actions",
                  flush=True)
    print(f"Verified {len(expected)} snapshots on {torch.cuda.get_device_name(0)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "parent"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
