"""Task 00462. Closed-loop cursor decisions from a completely frozen predictor."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from correction_model import check_base
import cursorblock_world as board
import eight
from eight_train import Observer
from eightlong_train import START, STOP, source
from priming_audit import require
from stream_live import save

LENGTH = 12000
AUDIT = tuple(sorted({*range(1, 10), 24, 25, 26, 500, 1602, 1862, LENGTH-1,
                      *range(1000, LENGTH+1, 1000)}))


def load(out, vision, control=None):
    codec, net = eight.initial(vision, "cuda")
    if control is None:
        weights = np.load(out/"demo"/"weights"/f"{STOP}.npy", allow_pickle=False)
        with np.load(out/"demo"/"optimizer"/f"{STOP}.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(weights, data["weights"], strict=True)
            require(int(data["steps"]) == STOP-7, "Incomplete demonstration training")
    else:
        data, _ = source(control)
        weights = data["weights"]
        require(int(data["steps"]) == START-7, "Expected original demonstration endpoint")
    vector_to_parameters(torch.from_numpy(weights).cuda(), net.parameters())
    require(all(not m.training and not any(p.requires_grad for p in m.parameters())
                for m in (codec, net)), "Both models must be frozen")
    # No optimizer is constructed or restored during live play.
    return SimpleNamespace(codec=codec, net=net), weights


def unchanged(model, reference, weights, *, match_vm445=False):
    check_base(model.codec, reference)
    require(not match_vm445 or not torch.is_grad_enabled(), "No gradients during matched inference")
    require(not model.net.training and all(p.requires_grad == match_vm445 and p.grad is None
                                           for p in model.net.parameters()), "Unexpected gradient state")
    actual = parameters_to_vector(model.net.parameters()).cpu().numpy()
    np.testing.assert_array_equal(actual, weights, strict=True)
    return hashlib.sha256(actual).hexdigest()


@torch.no_grad()
def rollout(model, weights, n=LENGTH, device="cuda"):
    game = eight.Game("play")
    data = eight.stream("play", n)
    reference = {k: w.detach().cpu().clone() for k, w in model.codec.state_dict().items()}
    history = torch.empty((n+eight.PAST, 64, 64), dtype=torch.uint8, device=device)
    history[:eight.PAST].copy_(torch.from_numpy(board.draw(*game.current)))
    predictions = np.empty((n, eight.FUTURE, 64, 64), np.uint8)
    ticks, hands = [], []
    reader = Observer(model)
    fingerprints = {"0": unchanged(model, reference, weights)}
    # vm445 issued its predictions under no_grad with this parameter flag on.
    # Matching that exact forward path removes one-gray-level rounding differences.
    model.net.requires_grad_(True)
    for i in range(n):
        # No future pixels are passed to read(). Only the action from frame one is executed.
        predictions[i] = reader.read(history[i:i+eight.PAST], i)
        if i+1 in AUDIT:
            ticks.append(i+1)
            hands.append(reader.history[0].cpu().numpy().copy())
        key = int(eight.actions(predictions[i, 0]))
        result = eight.advance(game, data, i, key)
        history[i+eight.PAST].copy_(torch.from_numpy(result))
        if (i+1) % 1000 == 0 or i+1 == n:
            fingerprints[str(i+1)] = unchanged(model, reference, weights, match_vm445=True)
            print("play", i+1, "verified frozen", "hits", data["hit"][:i+1].sum(),
                  "timeouts", data["timeout"][:i+1].sum(), flush=True)
    model.net.requires_grad_(False)
    unchanged(model, reference, weights)
    return data, predictions, dict(ticks=np.asarray(ticks), hands=np.stack(hands)), fingerprints


def play(out, vision, control=None):
    model, weights = load(out, vision, control)
    folder = (out if control is None else out/"control")/"play"
    folder.mkdir(parents=True)
    data, forecasts, snapshots, fingerprints = rollout(model, weights)
    save(folder/"stream.npz", data)
    save(folder/"audit.npz", snapshots)
    np.save(folder/"forecasts.npy", forecasts, allow_pickle=False)
    info = dict(demonstrations=STOP if control is None else START, vision=eight.VISION, ticks=LENGTH, updates=0,
                weights=fingerprints, world=eight.WORLD["play"], lights=eight.LIGHT["play"],
                device=torch.cuda.get_device_name(), torch=str(torch.__version__))
    (folder/"config.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vision", type=Path, required=True)
    ap.add_argument("--control", type=Path, help="Use the original 100k demonstration archive")
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        play(**vars(ap.parse_args()))
