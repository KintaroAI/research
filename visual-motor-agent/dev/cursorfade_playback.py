"""Exploratory paired Standard tests with and without outcome penalties, after training."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

import cursor_eval as play
import cursor_world
from cursorfade_train import Familiarity, choose
from cursorfade_verify import familiarity
from deepgrowth_eval import vector
from folio_eval import archive
from priming_audit import require
from salience import WIDTH
import square_check
from square_eval import feedback, rollout as play_original
import square_world as world
from stream_live import save

PAIRS = (("Stuck", 56000), ("Slow", 100000), ("Slow", 150000),
         ("Fade", 100000), ("Fade", 150000))


def assisted(starts, predict, light):
    """Keep actual forecast pixels distinct from what the simulator renders."""
    n = len(starts)
    board = np.full((n, 25, 2), -1, np.int16)
    board[:, 0] = starts[:, :2]
    initial = world.boards()[starts[:, 0], starts[:, 1]]
    history = np.repeat(initial[:, None], 24, axis=1)
    squares = np.zeros((n, 24, 4, 5, 8, 8), np.uint8)
    actions = np.zeros((n, 24), "S1")
    hit = np.zeros((n, 2), np.int16)
    limit = np.where(starts[:, 2] < 0, 1, 12)
    memories = [Familiarity() for _ in starts]
    inputs = hashlib.sha256()
    for i in range(24):
        live = np.flatnonzero(limit > i)
        if not len(live):
            break
        batch = history[live]
        inputs.update(batch)
        squares[live, i] = world.extract(predict(batch))
        for j, row in enumerate(live):
            cursor, goal = map(int, board[row, i])
            key = batch[j, -1].tobytes()
            levels = memories[row].observe(key, i)
            _, action = choose(squares[row, i], levels, .18*255)
            actions[row, i] = action
            new = cursor_world.move(cursor, action)
            target = goal
            if cursor == goal and action == "C":
                leg = int(hit[row, 0] > 0)
                hit[row, leg] = i+1
                if not leg and starts[row, 2] >= 0:
                    target = int(starts[row, 2])
                    limit[row] = i+13
                else:
                    limit[row] = i+1
            board[row, i+1] = new, target
            history[row, :16] = batch[j, 8:]
            history[row, 16:20] = world.signal(cursor, goal, action, light[row, i])
            history[row, 20:] = world.draw(new, target)
            memories[row].record(key, action, history[row, -1].tobytes())
    return dict(starts=starts, squares=squares, actions=actions, boards=board, hit=hit,
                history_sha256=np.array(inputs.hexdigest()))


def verify(data, light):
    """Rebuild choices from observed paths and independently replay executed commands."""
    active = data["actions"] != b""
    levels = data["squares"].mean((2, 4, 5), dtype=np.float64)
    decoded = square_check.decode(data["squares"])
    # Use integer sums for exact byte ties. Encode only the chosen command for the
    # second simulator, with the original raw predictions retained in data.
    executed = np.zeros_like(data["squares"])
    for row, t in zip(*np.nonzero(active), strict=True):
        path = [tuple(b) for b in data["boards"][row, :t+1]]
        f = familiarity(path, data["actions"][row, :t])
        score = levels[row, t]-(.18*255)*f
        winners = np.flatnonzero(score == score.max())
        ch = b"?"
        if len(winners) == 1:
            ch = world.COMMANDS[winners[0]].encode()
            executed[row, t, :, winners[0]] = 255
        require(ch == data["actions"][row, t], "Changed assisted decision")
    trial = square_check.simulate(data["starts"], executed, square_check.render(), light)
    for k, v in trial.items():
        np.testing.assert_array_equal(v, data[k], strict=True)
    return active & (decoded != data["actions"])


def compare(original, assisted, overrides):
    a, b = (x[:180] > 0 for x in (original, assisted))

    def counts(i):
        return dict(off=int(a[:, i].sum()), on=int(b[:, i].sum()),
                    gained=int((~a[:, i] & b[:, i]).sum()), lost=int((a[:, i] & ~b[:, i]).sum()))

    return dict(first=counts(0), both=counts(1), turns=int(overrides[:180].sum()),
                starts=int(overrides[:180].any(1).sum()))


@torch.inference_mode()
def run(out, vision):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Wrong test GPU")
    codec, net = play.initial(vision, "cuda")
    starts = play.trials()
    light = feedback(len(starts))
    folder = out/"playback"
    folder.mkdir(exist_ok=True)
    results = {}
    for name, t in PAIRS:
        source = out/"arms"/name
        w = vector(source, t, WIDTH)
        torch.nn.utils.vector_to_parameters(torch.from_numpy(w).cuda(), net.parameters())
        baseline = play_original(starts, lambda x: play.predict(codec, net, x, "cuda"), light)
        with np.load(source/"forecasts"/f"{t}.npz", allow_pickle=False) as old:
            for k in old:
                np.testing.assert_array_equal(baseline[k], old[k], strict=True)
        trial = assisted(starts, lambda x: play.predict(codec, net, x, "cuda"), light)
        changes = verify(trial, light)
        key = f"{name}-{t}"
        save(folder/f"{key}.npz", trial)
        results[key] = compare(baseline["hit"], trial["hit"], changes)
        print(key, results[key], flush=True)
    archive(folder/"summary.json", results, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
