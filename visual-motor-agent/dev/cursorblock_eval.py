"""Task 00437. Frozen Standard games and unassisted single-target obstacle trials."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from command_train import checked
import cursor_eval as play
from cursor_train import digest
import cursorblock_world as world
from deepgrowth_eval import vector
from deepgrowth_scores import identical
from movecheck import SOURCE
from priming_audit import require
from ratecontrol import manifest
from salience import WIDTH
import square_eval
import square_world as squares
from stream_live import save


def feedback():
    """Paired trials get the same light pattern at the same decision index."""
    light = squares.lights(360*12, world.TEST_SEED).reshape(360, 12, 4, 8, 8)
    light[1:72:2] = light[:72:2]
    return light


def rollout(starts, predict, light):
    """Only observed images enter predict. Stop each game at its first successful click."""
    n = len(starts)
    require(starts.shape == (n, 3) and starts.dtype == np.int16 and
            ((starts >= 0) & (starts < 36)).all() and (np.diff(np.sort(starts), axis=1) > 0).all(),
            "Invalid block trials")
    require(light.shape == (n, 12, 4, 8, 8) and light.dtype == np.uint8, "Invalid feedback")
    boards = np.full((n, 13, 3), -1, np.int16)
    boards[:, 0] = starts
    history = np.repeat(np.stack([world.draw(*s) for s in starts])[:, None], 24, axis=1)
    commands = np.zeros((n, 12, 4, 5, 8, 8), np.uint8)
    origin = np.zeros((n, 12, 4, 9), np.uint8)
    actions = np.zeros((n, 12), "S1")
    hit = np.zeros(n, np.int16)
    dy = np.array([-2, -1, 0, 1, 2, 0, 0, 0, 0])
    dx = np.array([0, 0, 0, 0, 0, -2, -1, 1, 2])
    inputs = hashlib.sha256()
    for t in range(12):
        active = np.flatnonzero(hit == 0)
        if not len(active):
            break
        batch = history[active]
        inputs.update(batch)
        frames = predict(batch)
        patches = squares.extract(frames)
        require(len(frames) == len(active), "Wrong batch of forecasts")
        commands[active, t] = patches
        actions[active, t] = squares.read(patches)
        for j, i in enumerate(active):
            c, g, b = map(int, boards[i, t])
            # Forecast cross pixels at the current cell, before seeing the actual outcome.
            origin[i, t] = frames[j, 4:][:, 20+8*(c//6)+dy, 12+8*(c%6)+dx]
            action = actions[i, t].decode()
            after = world.move(c, action, b)
            boards[i, t+1] = after, g, b
            if action == "C" and c == g:
                hit[i] = t+1
            elif t < 11:
                history[i, :16] = batch[j, 8:]
                history[i, 16:20] = world.signal(c, g, b, action, light[i, t])
                history[i, 20:] = world.draw(after, g, b)
    return dict(starts=starts, boards=boards, actions=actions, hit=hit, squares=commands,
                origin=origin, history_sha256=np.array(inputs.hexdigest()))


@torch.inference_mode()
def evaluate(out, parent, vision, follow):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Use the original evaluation card")
    files = manifest(parent, SOURCE)
    codec, net = play.initial(vision, "cuda")
    require(not any(m.training or any(p.requires_grad for p in m.parameters())
                    for m in (codec, net)), "Expected frozen evaluation")
    standard, blocks = play.trials(), world.trials()
    light, block_light = square_eval.feedback(len(standard)), feedback()

    def predict(history):
        return play.predict(codec, net, history, "cuda")

    for t in world.TICKS:
        for arm in world.ARMS:
            folder = out/"arms"/arm
            w = vector(folder, t, WIDTH, follow)
            torch.nn.utils.vector_to_parameters(torch.from_numpy(w).cuda(), net.parameters())
            empty = square_eval.rollout(standard, predict, light)
            data = rollout(blocks, predict, block_light)
            require(digest(torch.nn.utils.parameters_to_vector(net.parameters()).cpu().numpy())
                    == digest(w), "Evaluation changed predictor")
            if t == 0:
                path = checked(parent, files, "Ordinary/forecasts/100000.npz")
                with np.load(path, allow_pickle=False) as source:
                    identical(dict(source), empty)
            dest = folder/"forecasts"
            dest.mkdir(exist_ok=True)
            save(dest/f"{t}.npz", empty)
            save(dest/f"block_{t}.npz", data)
            pairs = (data["hit"][:72].reshape(36, 2) == 3).all(axis=1)
            print(arm, t, "unassisted Standard pairs", (empty["hit"][:180, 1] > 0).sum(),
                  "obstacle hits", (data["hit"] > 0).sum(), "three-turn pairs", pairs.sum(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--follow", action="store_true")
    evaluate(**vars(parser.parse_args()))
