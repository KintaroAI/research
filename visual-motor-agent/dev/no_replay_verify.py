"""Task 00273. Restore each nonterminal model and replay the following A episode."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

import cross_data
from correction_model import check_base
from shift_train import checkpoint, setup


def restart(trainer, state, tick):
    if tick not in range(0, 1000000, 40000) or state["tick"] != tick:
        raise ValueError("Expected a nonterminal checkpoint at this A tick")
    if state["updates"] != 900480 + tick//500*469:
        raise ValueError("Wrong starting AdamW clock")
    bank = trainer.bank
    bank.rows[0, 0].copy_(state["weights"])
    bank.rows[0, 1:].copy_(state["moments"])
    bank.steps.fill_(state["updates"])
    for group in bank.opt.param_groups:
        group["lr"] = 7.5e-6


def reference(trace, ep, images):
    first = ep*469
    digest = np.frombuffer(hashlib.sha256(images).digest(), np.uint8)
    np.testing.assert_array_equal(digest, trace["sha256"][ep], strict=True)
    span = slice(first, first+469)
    starts = np.arange(500*ep, 500*ep+469)
    np.testing.assert_array_equal(starts, trace["starts"][span], strict=True)
    return trace["losses"][span]


def verify(out, vision):
    folder = out/"QuarterLong"
    codec, _, trainer = setup("Pixels", vision, None)
    frozen = {k: v.cpu() for k, v in codec.state_dict().items()}
    with np.load(folder/"training.npz", allow_pickle=False) as data:
        trace = {k: data[k] for k in ("sha256", "starts", "losses")}
    actual = trainer.bank.rows.new_empty((469, 2))
    for tick in range(0, 1000000, 40000):
        state = checkpoint(folder, tick, "Pixels")
        restart(trainer, state, tick)
        ep = tick//500
        images = cross_data.frames("A", 1920+ep, None)
        expected = reference(trace, ep, images)
        batch = torch.from_numpy(images).cuda()
        for i in range(469):
            actual[i].copy_(trainer.step(batch[None, i:i+32])[2:4])
        np.testing.assert_array_equal(actual.cpu().numpy(), expected, strict=True)
        if trainer.bank.steps.item() != state["updates"]+469:
            raise ValueError("Wrong clock after replaying the episode")
        print("Matched", tick, "through", tick+500, flush=True)
    check_base(codec, frozen)
    print("Matched 25 restarts, 11,725 updates", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vision", type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        verify(**vars(parser.parse_args()))
