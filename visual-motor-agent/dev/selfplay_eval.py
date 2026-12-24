"""Task 00434. Test each predictor with raw and original feedback on the same boards."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from command_train import checked
import cursor_eval as play
from cursor_train import digest
import cursor_world
from deepgrowth_eval import vector
from movecheck import SOURCE
from priming_audit import require
from ratecontrol import manifest
from salience import WIDTH
from selfplay_train import TICKS, MODES, commands, result
from square_eval import feedback, rollout
import square_world as world
from stream_live import save


def predict_float(codec, net, history):
    batches = []
    for frames in torch.from_numpy(history).split(play.BATCH):
        past = codec.codes(frames.cuda())
        batches.append(codec.paint(past[:, -1:] + net.ahead_block(past)))
    images = torch.cat(batches).cpu().numpy()
    require(np.isfinite(images).all() and images.min() >= 0 and images.max() <= 1,
            "Invalid predicted frames")
    return images


def raw_rollout(starts, predict, examples=play.EXAMPLES):
    n = len(starts)
    examples = np.asarray(examples, dtype=np.int16)
    boards = np.full((n, 25, 2), -1, np.int16)
    boards[:, 0] = starts[:, :2]
    images = world.boards()[starts[:, 0], starts[:, 1]]
    history = np.repeat(images[:, None], 24, axis=1).astype(np.float32)
    actions = np.zeros((n, 24), "S1")
    squares = np.zeros((n, 24, 4, 5, 8, 8), np.float32)
    forecasts = np.zeros((len(examples), 24, 8, 64, 64), np.uint8)
    hit = np.zeros((n, 2), np.int16)
    deadline = np.where(starts[:, 2] == -1, 1, play.LIMIT)
    inputs = hashlib.sha256()
    for i in range(24):
        rows = np.flatnonzero(deadline > i)
        if not len(rows):
            break
        batch = history[rows]
        inputs.update(batch)
        frames = predict(batch)
        require(frames.shape == (len(rows), 8, 64, 64) and frames.dtype == np.float32,
                "Expected raw predictions")
        crops = np.stack([frames[:, :4, world.Y:world.Y+8, x:x+8] for x in world.X], axis=2)
        selected = commands(crops)
        squares[rows, i] = crops
        actions[rows, i] = selected
        sample = deadline[examples] > i
        forecasts[sample, i] = np.rint(frames[np.searchsorted(rows, examples[sample])]*255).astype(np.uint8)
        for j, row in enumerate(rows):
            current = tuple(map(int, boards[row, i]))
            c, goal = current
            action = str(selected[j])
            if action == "C" and c == goal:
                leg = int(hit[row, 0] > 0)
                hit[row, leg] = i+1
                if leg == 0 and starts[row, 2] != -1:
                    goal = int(starts[row, 2])
                    deadline[row] = i+1+play.LIMIT
                else:
                    deadline[row] = i+1
            following = (cursor_world.move(c, action), goal)
            boards[row, i+1] = following
            if i+1 < deadline[row]:
                history[row, :16] = batch[j, 8:]
                history[row, 16:] = result(current, following, crops[j], action)
    return dict(starts=starts, boards=boards, actions=actions, hit=hit, squares=squares,
                examples=examples, forecasts=forecasts, history_sha256=np.array(inputs.hexdigest()))


@torch.inference_mode()
def run(out, parent, vision, mode, follow):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Different test card")
    files = manifest(parent, SOURCE)
    initial = checked(parent, files, "Ordinary/forecasts/100000.npz")
    codec, net = play.initial(vision, "cuda")
    require(not any(m.training or any(p.requires_grad for p in m.parameters())
                    for m in (codec, net)), "Expected frozen assessment")
    starts = play.trials()
    light = feedback(len(starts))
    for t in TICKS:
        w = vector(out/"Live", t, WIDTH, follow)
        if t == 0:
            info = json.loads((out/"Live"/"info.json").read_text())
            require(info["mode"] == mode, "Wrong continuation")
            src = checked(parent, files, "Ordinary/weights/100000.npy")
            np.testing.assert_array_equal(w, np.load(src, allow_pickle=False), strict=True)
        torch.nn.utils.vector_to_parameters(torch.from_numpy(w).cuda(), net.parameters())
        for name in ("Standard", "Raw"):
            if name == "Standard":
                data = rollout(starts, lambda x: play.predict(codec, net, x, "cuda"), light)
                if t == 0:
                    with np.load(initial, allow_pickle=False) as prior:
                        require(set(prior) == set(data), "Changed baseline fields")
                        for k in prior:
                            np.testing.assert_array_equal(prior[k], data[k], strict=True)
            else:
                data = raw_rollout(starts, lambda x: predict_float(codec, net, x))
            folder = out/name/"forecasts"
            folder.mkdir(parents=True, exist_ok=True)
            save(folder/f"{t}.npz", data)
            row = play.scores(data)["held"]
            print(mode, name, t, "first and both", row["hit"], row["second"], flush=True)
        require(digest(torch.nn.utils.parameters_to_vector(net.parameters()).cpu().numpy())
                == digest(w), "Predictor changed in assessment")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--follow", action="store_true")
    for flag in ("out", "parent", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
