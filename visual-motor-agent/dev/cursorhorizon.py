"""Task 00451. Imagine commands and consequences without seeing the simulator again."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from correction_model import check_base
import cursor_eval as play
import cursorblock_world as world
from deepgrowth import extend
from priming_audit import require
from ratecontrol_check import manifest, verified
import square_world as squares
from stream_live import save

PARENT = "dd4cc163bc90cb251d54d5db7dfdbce0cd253a0430d6c34983bddbe5ec00bc59"
LIMIT = 12
Y = (17 + 8*(np.arange(36)//6))[:, None, None] + np.arange(7)[None, :, None]
X = (9 + 8*(np.arange(36)%6))[:, None, None] + np.arange(7)[None, None, :]


def layouts(path):
    with np.load(path, allow_pickle=False) as data:
        teach, blocks = data["teach"], data["blocks"]
    new = np.flatnonzero((teach[:, 3] != 0) | np.r_[False, teach[:-1, 1] != teach[:-1, 2]])
    _, first = np.unique(teach[new, :2], axis=0, return_index=True)
    rows = new[np.sort(first)]
    clear = np.column_stack((teach[rows, :2], blocks[rows, 0]))
    empty = np.column_stack((play.trials()[:180, :2], np.full(180, -1)))
    blocked = world.trials()[72:216]
    require(len(clear) == 672, "Missing familiar starts")
    groups = np.repeat(np.array(["empty", "clear", "blocked"], "S12"), [180, 672, 144])
    return np.vstack((empty, clear, blocked)).astype(np.int16), groups


def images(starts):
    return np.stack([squares.draw(c, g) if b == -1 else world.draw(c, g, b)
                     for c, g, b in starts.astype(int)])


def dream(codec, net, history, limit):
    z = codec.codes(history)
    require(z.shape[1] == 6, "Expected six observed codes")
    frames = []
    for _ in range(limit):
        future = z[:, -1:] + net.ahead_block(z)
        require(future.shape == z[:, :2].shape, "Expected one joint command and outcome")
        frames.append(codec.paint(future))
        z = torch.cat((z[:, 2:], future), 1)
    pixels = torch.stack(frames, 1)
    require(torch.isfinite(pixels).all().item(), "Nonfinite forecast")
    return (255*pixels).round().clamp(0, 255).byte().cpu().numpy()


def templates():
    tiles = [squares.draw(c, g)[17:24, 9:16] for c, g in [(1, 2), (0, 1), (1, 0), (0, 0)]]
    return np.stack(tiles + [np.full((7, 7), world.GRAY, np.uint8)])


def reference(codec, device):
    """Render a single object in each position against an otherwise empty grid."""
    raw = templates()
    blank = squares.draw(0, 0)
    blank[17:24, 9:16] = raw[0]
    boards = np.broadcast_to(blank, (36, 5, 64, 64)).copy()
    for cell in range(36):
        boards[cell, :, Y[cell], X[cell]] = raw.transpose(1, 2, 0)
    frames = np.repeat(boards.reshape(-1, 1, 64, 64), 4, 1)
    painted = codec.paint(codec.codes(torch.from_numpy(frames).to(device)))
    gray = (255*painted.mean(1)).cpu().numpy().reshape(36, 5, 64, 64)
    return gray[np.arange(36)[:, None, None], :, Y, X].transpose(0, 3, 1, 2).copy()


def locate(mask):
    count = mask.sum(-1)
    return np.where(count == 1, mask.argmax(-1), np.where(count > 1, -2, -1))


def decode(frames, bank):
    tiles = frames.mean(-3, dtype=np.float32)[..., Y, X]
    scores = [np.square(tiles-t).sum((-1, -2)) for t in np.moveaxis(bank, -3, 0)]
    k = np.argmin(np.stack(scores, -1), -1)
    return np.stack([locate((k == 1) | (k == 3)), locate((k == 2) | (k == 3)),
                     locate(k == 4)], -1).astype(np.int16)


def simulate(starts, actions, decoded):
    n, length = actions.shape
    actual = np.repeat(starts[:, None], length+1, axis=1)
    hit = np.zeros(n, np.int16)
    for i, (c, g, b) in enumerate(starts):
        for t, command in enumerate(actions[i].astype(str), 1):
            if command == "C" and c == g:
                hit[i] = t
                actual[i, t:, 0] = c
                break
            c = world.move(c, command, b)
            actual[i, t, 0] = c
    valid = np.arange(1, length+1) < np.where(hit, hit, length+1)[:, None]
    correct = valid & (actions != b"?") & (actual[:, 1:] == decoded).all(-1)
    return dict(actual=actual, hit=hit, valid=valid, correct=correct,
                prefix=np.logical_and.accumulate(correct, axis=1))


@torch.inference_mode()
def evaluate(out, parent, vision):
    torch.use_deterministic_algorithms(True)
    files = manifest(parent, PARENT)
    starts, group = layouts(verified(parent, files, "demos.npz"))
    codec, net = play.initial(vision, "cuda")
    extend(net, "cuda").eval().requires_grad_(False)
    fixed = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    require(not any(m.training or any(p.requires_grad for p in m.parameters()) for m in (codec, net)),
            "Expected frozen evaluation")
    weights = np.load(verified(parent, files, "demos/Ramp/weights/1000000.npy"), allow_pickle=False)
    vector_to_parameters(torch.from_numpy(weights).cuda(), net.parameters())
    bank = reference(codec, "cuda")
    forecasts = []
    for batch in torch.from_numpy(images(starts)).split(play.BATCH):
        size = len(batch)
        padded = torch.cat((batch, batch[-1:].expand(play.BATCH-size, -1, -1)))
        history = padded[:, None].repeat(1, 24, 1, 1).cuda()
        forecasts.append(dream(codec, net, history, LIMIT)[:size])
    check_base(codec, fixed)
    np.testing.assert_array_equal(parameters_to_vector(net.parameters()).cpu().numpy(), weights, strict=True)
    predictions = np.concatenate(forecasts)
    actions = squares.read(squares.extract(predictions.reshape(-1, 8, 64, 64))).reshape(-1, LIMIT).astype("S1")
    decoded = decode(predictions[:, :, 4:], templates())
    calibrated = decode(predictions[:, :, 4:], bank)
    result = simulate(starts, actions, decoded)
    print(len(starts), "starts,", LIMIT, "steps,", int(result["valid"].sum()), "scored boards")
    out.mkdir(exist_ok=True, parents=True)
    save(out/"dreams.npz", dict(starts=starts, group=group, predictions=predictions, actions=actions,
                               bank=bank, decoded=decoded, calibrated=calibrated, **result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    evaluate(**vars(parser.parse_args()))
