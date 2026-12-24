"""Task 00437. Independently rebuild live visual histories, forecasts and boundary updates."""
import argparse
from pathlib import Path

import numpy as np
import torch

from cursorblock_verify import END, OPTIMIZER, TICKS, lights
from cursorfade_audit import check_prediction, state
from selfplay_verify import R, V, boards, inherited, prior, require, window


class Table:
    """Paint each obstacle on demand over the independent empty-board renderer."""
    def __init__(self):
        self.images = boards().reshape(36, 36, 64, 64)

    def __getitem__(self, triple):
        c, g, b = map(int, triple)
        require(0 <= min(c, g, b) and max(c, g, b) < 36 and b not in (c, g),
                "Invalid board in visual replay")
        image = self.images[c, g].copy()
        row, col = divmod(b, 6)
        y, x = 20+8*row, 12+8*col
        image[y-3:y+4, x-3:x+4] = 122
        return image


def replay(folder, codec, net, table, signals, initial):
    with np.load(folder/"stream.npz", allow_pickle=False) as live:
        squares, errors = live["squares"], live["errors"]
        before, after, reset, actions = (live[k] for k in ("before", "after", "reset", "actions"))

    def observed(t):
        # Only a timeout truncates context. A click keeps the old action and refreshed board.
        return window(t, table, before, after, reset, None, actions, signals)

    def snapshot(t):
        return state(folder/f"optimizer/{t}.npz", 100000+t)

    for t in sorted(set(TICKS) | set(OPTIMIZER)):
        saved = initial if t == 0 else snapshot(t) if t in OPTIMIZER else None
        if t in TICKS:
            vector = np.load(folder/f"weights/{t}.npy", allow_pickle=False)
            if saved is not None:
                R.exact(saved["weights"], vector, "optimizer and saved predictor")
        else:
            vector = saved["weights"]
        if t < END:
            check_prediction(codec, net, vector, observed(t+1), squares[t], errors[t])
        if t in (1, END):
            old = initial if t == 1 else snapshot(t-1)
            batch = torch.from_numpy(observed(t)[None]).cuda()
            losses, grad = prior.gradient(codec, net, torch.from_numpy(old["weights"]).cuda(), batch)
            R.exact(losses, errors[t-1, :2], "independently computed losses")
            delta = R.adam(old, saved, grad, 3.e-6)
            print(folder.name, t, "verified Adam. Maximum errors", delta, flush=True)
    print(folder.name, "verified sampled command predictions, boards and losses", flush=True)


def run(out, parent, vision):
    torch.use_deterministic_algorithms(True)
    require("4090" in torch.cuda.get_device_name(), "Use the original training card")
    initial = inherited(parent)
    table, signals = Table(), lights(END)
    codec, net = V.initial(vision, "cuda")
    net.requires_grad_(True)
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    for name in ("Ordinary", "Explorer"):
        replay(out/"arms"/name, codec, net, table, signals, initial)
    V.check_base(codec, frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
