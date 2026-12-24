"""Task 00427. Tap the unchanged vm-00411 next-command prediction."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from command_train import checked
from correction_model import check_base
from cursor_eval import initial, vector
from cursor_train import digest
import cursor_world as world
from folio_eval import archive
from priming_audit import require
from ratecontrol import manifest
import shared_vision
import square_world as squares
from stream_live import save

SOURCE = "bd4d012bf9ba9e915d2ecad9d0616ba3d38f372825ebe3097d9f14e10bea0307"
FULL = squares.FULL
TICKS = (0, 6000, 100000, 100008, 100016, 100032, 100500, 110000, 200000,
         300000, 300500, 302000, 306000, 312000)
SCHEDULE = {arm: TICKS for arm in FULL}
SCHEDULE["Fresh"] = TICKS[2:7]
STAGES = ("vision", "L1", "L2", "L3", "L4", "L5", "L6", "Norm", "pixels")
TEST = 180
CODES = "UDLRC?"


def layouts():
    splits, legal = world.layouts()
    eligible = np.asarray(sorted(legal), np.int16)
    directions = np.array([world.teacher(int(a), int(b)) for a, b in eligible])
    rng = np.random.default_rng(42701)
    indices = np.concatenate([rng.permutation(np.flatnonzero(directions == c))[:57]
                              for c in CODES[:4]])
    pairs = np.vstack([splits["held"][:, :2], eligible[indices]]).astype(np.int16)
    y = np.array([CODES.index(world.teacher(int(a), int(b))) for a, b in pairs], np.uint8)
    require(len(eligible) == 672 and np.unique(pairs, axis=0).shape == (408, 2)
            and np.bincount(y[:TEST]).tolist() == [15, 15, 75, 75]
            and np.bincount(y[TEST:]).tolist() == [57]*4, "Unexpected board split")
    return pairs, y


def exposure(path, pairs):
    with np.load(path, allow_pickle=False) as f:
        views = [f[k][:, :2].astype(int) for k in ("teach", "return")]
    visits = []
    for rows in views:
        freq = Counter(map(tuple, rows))
        counts = [freq[tuple(pair)] for pair in pairs]
        require(not any(counts[:TEST]), "Test board present in demonstrations")
        visits.append(dict(exposed=sum(x > 0 for x in counts[TEST:]), minimum=min(counts[TEST:])))
    require(visits[0]["exposed"] == 228, "Unexposed classifier inputs")
    return visits


def capture(codec, net, histories, batch=64):
    """Only observe residual streams. Do not insert a reader into the forecast path."""
    parts = {k: [] for k in (*STAGES[:-1], "squares")}

    def tap(name, start):
        def keep(_layer, _args, result):
            tokens = result[:, start:start+4]
            require(tokens.shape[1:] == (4, 192), "Unexpected token dimensions")
            parts[name].append(tokens.flatten(1).cpu().numpy())
        return keep

    require(len(net.blocks) == 6 and net.tokens == 16 and net.block == 2 and not net.echo,
            "Expected 16 tokens per clip, two future clips and six blocks")
    handles = [layer.register_forward_hook(tap(f"L{i}", 96))
               for i, layer in enumerate(net.blocks, 1)]
    handles.append(net.norm.register_forward_hook(tap("Norm", 0)))
    try:
        for h in histories.split(batch):
            z = codec.codes(h)
            require(z.shape[1:] == (6, 64, 4, 4), "Wrong clip representation")
            parts["vision"].append(z[:, -1].flatten(1).cpu().numpy())
            pixels = codec.paint(z[:, -1:] + net.ahead_block(z))
            require(torch.isfinite(pixels).all().item(), "Nonfinite prediction")
            frames = pixels.mul(255).round().clamp(0, 255).byte().cpu().numpy()
            parts["squares"].append(squares.extract(frames))
    finally:
        for handle in handles:
            handle.remove()
    arrays = {k: np.concatenate(v) for k, v in parts.items()}
    patches = arrays["squares"]
    arrays["pixels"] = patches.mean(axis=(1, 3, 4), dtype=np.float32)
    arrays["native"] = np.array([CODES.index(c) for c in squares.read(patches)], np.uint8)
    for key in STAGES:
        require(len(arrays[key]) == len(histories) and np.isfinite(arrays[key]).all(),
                "Missing or nonfinite activations")
    return arrays


@torch.inference_mode()
def run(out, parent, vision):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Use the original evaluation card")
    files = manifest(parent, SOURCE)
    codec, net = initial(vision, "cuda")
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    require(not net.training and not any(p.requires_grad for p in net.parameters()),
            "Trainable predictor")
    pairs, labels = layouts()
    visits = exposure(checked(parent, files, "demos.npz"), pairs)
    (out/"features").mkdir(parents=True, exist_ok=True)
    save(out/"boards.npz", dict(pairs=pairs, labels=labels))
    images = squares.boards()[pairs[:, 0], pairs[:, 1]]
    histories = torch.from_numpy(images[:, None].repeat(24, axis=1)).cuda()
    checks = {}
    for arm, ticks in SCHEDULE.items():
        for t in ticks:
            for entry in (f"weights/{t}.npy", f"state_{t}.json"):
                checked(parent, files, f"{arm}/{entry}")
            weights = vector(parent/arm, t)
            before = digest(weights)
            torch.nn.utils.vector_to_parameters(torch.from_numpy(weights).cuda(), net.parameters())
            data = capture(codec, net, histories)
            check_base(codec, frozen)
            after = torch.nn.utils.parameters_to_vector(net.parameters()).cpu().numpy()
            require(digest(after) == before and all(p.grad is None for p in net.parameters()),
                    "Predictor was changed")
            path = checked(parent, files, f"{arm}/forecasts/{t}.npz")
            with np.load(path, allow_pickle=False) as saved:
                require(np.array_equal(saved["starts"][:TEST, :2], pairs[:TEST])
                        and np.array_equal(saved["squares"][:TEST, 0], data["squares"][:TEST]),
                        "Frozen forecast changed")
            key = f"{arm}_{t}"
            checks[key] = before
            save(out/"features"/f"{key}.npz", data)
            print(key, "matched all 180 command patches, frozen", flush=True)
    archive(out/"capture.json", dict(source=SOURCE, vision=shared_vision.SHA256,
                                     device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                                     cuda=torch.version.cuda, visits=visits, predictors=checks), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent", "vision"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
