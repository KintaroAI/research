"""Task 00274. Reproduce each stored visit and the first episode back on A."""
import argparse
from pathlib import Path

import numpy as np
import torch

import cross_data
from correction_model import check_base
from no_replay_verify import reference
from recovery_train import plan, restore
from shift_train import setup


def samples():
    """Pick the visits from the original two-episode schedule independently of training."""
    full = plan()
    yield 0, [("A", 1920)]
    for visit in range(1, 25):
        # The original visit starts after 80 A episodes and two per earlier visit.
        first = 82*visit-2
        old = full[first]
        if old[0] != "Discs" or full[first+2] != ("A", 1920+80*visit):
            raise ValueError("Unexpected reference visit")
        yield 81*visit-1, [old, full[first+2]]


def verify(out, vision, tape):
    folder = out/"HalfReplay"
    frames = cross_data.discs(tape)
    codec, _, trainer = setup("Pixels", vision, None)
    frozen = {k: v.cpu() for k, v in codec.state_dict().items()}
    with np.load(folder/"training.npz", allow_pickle=False) as data:
        trace = {k: data[k] for k in ("sha256", "starts", "losses")}
    actual = trainer.bank.rows.new_empty((469, 2))
    restarts = 0
    for start, episodes in samples():
        restore(trainer, folder, 500*start, start, memory=False)
        restarts += 1
        for ep, (rule, index) in enumerate(episodes, start):
            images = cross_data.frames(rule, index, frames)
            expected = reference(trace, ep, images)
            batch = torch.from_numpy(images).cuda()
            for i in range(469):
                actual[i].copy_(trainer.step(batch[None, i:i+32])[2:4])
            np.testing.assert_array_equal(actual.cpu().numpy(), expected, strict=True)
            if trainer.bank.steps.item() != 900480 + (ep+1)*469:
                raise ValueError("Wrong step after restart")
        print("Matched", start*500, "through", (start+len(episodes))*500, flush=True)
    check_base(codec, frozen)
    if restarts != 25 or trainer.count != 49*469:
        raise ValueError("Incomplete restart coverage")
    print(f"Matched {restarts} restarts, {trainer.count:,} updates", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "vision", "tape"):
        parser.add_argument("--"+key, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        verify(**vars(parser.parse_args()))
