"""Task 00448. Frozen counterfactuals on matched boards, histories and command lighting."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from correction_model import check_base
import cursor_eval as play
import cursorblock_eval as standard
import cursorblock_world as world
from cursorfade_train import ALPHA, Familiarity, winner
from cursorfork import ARMS, LIMIT, MODES, PARENT, SETS, TICK
from deepgrowth_scores import identical
from priming_audit import require
from ratecontrol_check import manifest, verified
from salience import WIDTH
from selfplay_train import patches
from stream_live import save


def scores(history, codec, net):
    """Use the unrounded training-time command squares, with a fixed forward batch size."""
    chunks = []
    for data in torch.from_numpy(history).split(play.BATCH):
        size = len(data)
        if size < play.BATCH:
            data = torch.cat((data, data[-1:].expand(play.BATCH-size, -1, -1, -1)))
        z = codec.codes(data.to(device="cuda", dtype=torch.float32))
        pixels = codec.paint(z[:, -1:] + net.ahead_block(z))
        values = patches(pixels)[:size].cpu().numpy()
        chunks.append(values.mean((1, 3, 4), dtype=np.float64))
    result = np.concatenate(chunks)
    require(result.shape == (len(history), 5) and result.min() >= 0 and result.max() <= 1,
            "Wrong command scores")
    return result


def initial(inputs, carry):
    current = np.stack([world.draw(*s) for s in inputs["starts"]])
    history = np.repeat(current[:, None], 24, axis=1)
    if carry:
        history[:, :20] = inputs["past"]
    return history


def rollout(inputs, mode, predict):
    """One memory per new target. History is reset only in the reset conditions."""
    require(mode in MODES, "Unknown memory switch")
    history = initial(inputs, mode.startswith("carry"))
    use_visits = mode.endswith("_on")
    n = len(history)
    boards = np.full((n, LIMIT+1, 3), -1, np.int16)
    boards[:, 0] = inputs["starts"]
    hit = np.zeros(n, np.int16)
    actions, proposed = np.zeros((2, n, LIMIT), "S1")
    brightness, familiarity = np.zeros((2, n, LIMIT, 5), np.float64)
    memories = [Familiarity() for _ in range(n)]
    trace = hashlib.sha256()
    for t in range(LIMIT):
        active = np.flatnonzero(hit == 0)
        if not len(active):
            break
        batch = history[active]
        trace.update(batch)
        brightness[active, t] = predict(batch)
        for j, i in enumerate(active):
            c, g, b = map(int, boards[i, t])
            key = batch[j, -1].tobytes()
            values = brightness[i, t]
            visits = memories[i].observe(key, t+1)
            familiarity[i, t] = visits
            proposal = winner(values)
            chosen = winner(values-ALPHA*visits) if use_visits else proposal
            proposed[i, t], actions[i, t] = proposal, chosen
            new = world.move(c, chosen, b)
            boards[i, t+1] = new, g, b
            if chosen == "C" and c == g:
                hit[i] = t+1
            elif t+1 < LIMIT:
                image = world.draw(new, g, b)
                memories[i].record(key, chosen, image.tobytes())
                history[i, :16] = batch[j, 8:]
                history[i, 16:20] = world.signal(c, g, b, chosen, inputs["lights"][i, t])
                history[i, 20:] = image
    return dict(boards=boards, hit=hit, actions=actions, proposed=proposed,
                brightness=brightness, familiarity=familiarity, history_sha256=np.array(trace.hexdigest()))


@torch.inference_mode()
def run(out, parent, vision):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Use the original card")
    files = manifest(parent, PARENT)
    codec, net = play.initial(vision, "cuda")
    fixed = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    for arm in ARMS:
        path = verified(parent, files, f"arms/{arm}/weights/{TICK}.npy")
        weights = np.load(path, allow_pickle=False)
        require(weights.dtype == np.float32 and weights.shape == (WIDTH,) and np.isfinite(weights).all(),
                "Different predictor")
        vector_to_parameters(torch.from_numpy(weights).cuda(), net.parameters())
        original = {k: v.cpu().clone() for k, v in net.state_dict().items()}
        current = standard.rollout(world.trials(), lambda x: play.predict(codec, net, x, "cuda"),
                                   standard.feedback())
        ref = verified(parent, files, f"arms/{arm}/forecasts/block_{TICK}.npz")
        with np.load(ref, allow_pickle=False) as saved:
            identical(dict(saved), current)
        save(out/arm/"classic.npz", current)
        print(arm, "reproduced all 360 original games", flush=True)
        for label in SETS:
            dest = out/arm/label
            with np.load(dest/"inputs.npz", allow_pickle=False) as source:
                inputs = dict(source)
            for mode in MODES:
                data = rollout(inputs, mode, lambda x: scores(x, codec, net))
                check_base(codec, fixed)
                check_base(net, original)
                np.testing.assert_array_equal(parameters_to_vector(net.parameters()).cpu().numpy(),
                                              weights, strict=True)
                save(dest/f"{mode}.npz", data)
                print(arm, label, mode, "hits", np.count_nonzero(data["hit"]),
                      "of", len(data["hit"]), flush=True)
            del inputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "parent", "vision"):
        parser.add_argument("--"+arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
