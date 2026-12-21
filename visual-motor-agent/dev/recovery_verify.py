"""Restart task 00272's 50 replay visits from saved optimizer states on CUDA."""
import argparse
from pathlib import Path

import numpy as np
import torch

import recovery_train as R


def from_visit(out, small, dual_replay, visits, arm, visit):
    """Find the pre-visit AdamW checkpoint and the loss slice for three episodes."""
    if arm not in ("Quarter", "Split") or not 1 <= visit <= 25:
        raise ValueError("Expected Quarter or Split, visit 1 through 25")
    start = 82*visit - 2
    if arm == "Quarter" and visit > 6:
        pos = start - 492
        return out/"Main", pos*500, out/"Main", pos
    if arm == "Quarter":
        src, tick, job = small/"SmallReplay", start*500, "Early"
    elif visit <= 6:
        src, tick, job = dual_replay/"DualReplay", start*500, "History"
    else:
        src, tick, job = visits/"Visits", (start-492)*500, "History"
    return src, tick, out/job, (visit-1)*22


def check_overlap(out):
    with np.load(out/"Early"/"training.npz") as early, np.load(out/"Main"/"training.npz") as main:
        for k, count in (("episode", 20), ("sha256", 20), ("losses", 20*469)):
            np.testing.assert_array_equal(early[k][-count:], main[k][:count], strict=True)


def verify(out, vision, tape, small, dual_replay, visits):
    check_overlap(out)
    stream = R.plan()
    video = R.data.discs(tape)
    for arm in ("Quarter", "Split"):
        memory = arm == "Split"
        codec, _, trainer = R.T.setup("Pixels", vision, None, memory=memory)
        frozen = {k: v.cpu() for k, v in codec.state_dict().items()}
        for j in range(1, 26):
            folder, tick, trace, pos = from_visit(out, small, dual_replay, visits, arm, j)
            start = 82*j-2
            R.restore(trainer, folder, tick, start, memory)
            R.export(out/"weights", f"{j:02}_pre", trainer, memory, True)
            rows = trainer.bank.rows.new_empty((3*469, 2))
            for ep in range(3):
                kind, index = stream[start+ep]
                if kind != ("A" if ep == 2 else "Discs"):
                    raise ValueError("Wrong visit sequence")
                x = torch.from_numpy(R.data.frames(kind, index, video)).cuda()
                for i in range(469):
                    rows[ep*469+i].copy_(trainer.step(x[None, i:i+32])[2:4])
                if ep:
                    suffix = "0" if ep == 1 else "500"
                    R.export(out/"weights", f"{j:02}_{suffix}", trainer, memory, True)
                if arm == "Quarter" and ep == 1 and j in (6, 25):
                    target = R.T.checkpoint(out/"Main", 0 if j == 6 else 779000, "Pixels")
                    torch.testing.assert_close(trainer.bank.rows[0, 1:].cpu(), target["moments"], atol=0, rtol=0)
            if trainer.bank.steps.item() != 900480 + (start+3)*469:
                raise ValueError("Wrong clock after restarting a visit")
            with np.load(trace/"training.npz") as saved:
                np.testing.assert_array_equal(saved["episode"][pos:pos+3], np.arange(start, start+3))
                np.testing.assert_array_equal(rows.cpu().numpy(), saved["losses"][pos*469:(pos+3)*469], strict=True)
            print("Matched", arm, j, "pre, post, +500 and 1,407 loss pairs", flush=True)
        R.check_base(codec, frozen)
    print("Matched 50 visits, 70,350 updates and the 10k visit-six overlap", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "vision", "tape", "small", "dual-replay", "visits"):
        p.add_argument("--"+arg, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        verify(**vars(p.parse_args()))
