"""Task 00391. Apply at most one high-error update per group of eight overlapping targets."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

from correction_model import check_base
from folio_eval import archive
from livefive import (A, ARMS, FRAMES, FULL, N, Router,
                      SAVES, SEED, STRIDE, base, inputs, issue, load_weights, measure, prepare, times)
from priming_audit import require

MEDIA_RULE = "Both skip seven updates after a loss above 0.10. Quarter requires over 25% improvement."


class Cooldown:
    def __init__(self):
        self.remaining = 0

    def allow(self):
        if self.remaining:
            self.remaining -= 1
            return False
        return True

    def observed(self, losses):
        # Exclude skipped ticks. Testing a loss itself never cancels that update.
        if float(losses[0]+losses[1]) > .1:
            self.remaining = 7


def mask(losses):
    """Independently mark the union of the seven ticks following each high update."""
    large = losses[:, 0]+losses[:, 1]
    fired = large.astype(np.float64) > .1
    after = np.convolve(fired.astype(np.int32), [0]+[1]*7, mode="full")[:len(fired)]
    require(not (fired & (after != 0)).any(), "A skipped update triggered a pause")
    return after != 0


def audit(out, vision, discs, prior, workers, replay, number):
    import livefive_check as check
    def decisions(arm, costs, stride, length):
        selected, writers = check.decisions(arm, costs, stride, length)
        with np.load(out/arm/"training.npz") as f:
            writers[mask(f["losses"])] = 5
        return selected, writers
    check.audit(out, vision, discs, prior, workers, replay, number, policy=decisions)


def compare(out, control):
    summary = {}
    for arm in ARMS:
        def load(root):
            with np.load(root/arm/"training.npz") as f:
                return dict(f)
        a, b = load(out), load(control)
        require((b["writes"] < 5).all(), "Unexpected skips in control")
        j = int(np.flatnonzero(a["writes"] == 5)[0])
        require(j > 0, "Skipped before learning")
        before = len(range(24, j+32, 16))
        for k in ("writes", "losses"):
            np.testing.assert_array_equal(a[k][:j], b[k][:j], strict=True)
        for k in ("active", "scores"):
            np.testing.assert_array_equal(a[k][:before], b[k][:before], strict=True)
        clips = [np.load(p/arm/"live.npy", mmap_mode="r")[:before] for p in (out, control)]
        np.testing.assert_array_equal(*clips, strict=True)
        summary[arm] = dict(matched_updates=j, first_skip=j+32, matched_clips=before)
    archive(out/"prefix.json", summary, False)


def fit(out, arm, vision, discs, prior, spec):
    frames = inputs(prior, spec)
    codec, trainers, source = A.initialize(vision, discs, N)
    visual = {k:v.cpu() for k, v in codec.state_dict().items()}
    folder = prepare(out, arm, spec, codec, source)
    route, gate = spec.Router(arm), spec.Cooldown()
    decisions = times(len(frames), spec.STRIDE)
    n = len(decisions)
    chosen, active = np.empty((2, n), np.uint8)
    scores = np.empty((n, N, 2), np.float32)
    writes = np.full(len(frames)-31, N, np.uint8)
    losses = torch.zeros((len(writes), 2), dtype=torch.float32, device=frames.device)
    live = frames.new_empty((n, 8, 64, 64))
    base.snapshot(folder, 0, trainers, True)
    start = time.monotonic()
    incumbent, pending, j = 0, None, 0
    for t in range(24, len(frames)+1):
        # At t only frames[:t] have arrived. Process the outstanding prediction
        # before applying this tick's gradient. There is no reset on world changes.
        if j < n and t == decisions[j]:
            scores[j] = measure(codec, pending, frames[None, t-8:t])
            incumbent = route.observe(scores[j])
            require(0 <= incumbent < N, "Invalid winner")
            chosen[j] = incumbent
            pending = None
            j += 1
        if t >= 32:
            writer = route.write() if gate.allow() else N
            require(writer in (incumbent, N), "Invalid learner")
            writes[t-32] = writer
            if writer < N:
                batch = frames[None, t-32:t]
                losses[t-32].copy_(trainers[writer].step(batch)[2:4])
                gate.observed(losses[t-32])
        if j < n and t == decisions[j]-8:
            require(pending is None, "Overlapping forecasts")
            pending = issue(codec, trainers, frames[None, t-24:t])
            active[j] = incumbent
            live[j].copy_((pending[1][incumbent, 0]*255).round().clamp(0, 255).byte())
        if t in spec.SAVES:
            check_base(codec, visual)
            counts = np.bincount(writes[:t-31], minlength=N+1)
            for i, trainer in enumerate(trainers):
                require(trainer.count == counts[i] and trainer.bank.steps.item() == A.PRIOR+counts[i],
                        "Wrong model clock")
            require(torch.isfinite(losses[:t-31]).all().item(), "Bad training losses")
            base.snapshot(folder, t, trainers, t in spec.FULL)
            print(arm, t, counts.tolist(), "decisions", j, "switches",
                  int((chosen[1:j] != chosen[:j-1]).sum()), round(time.monotonic()-start, 2),
                  "seconds", flush=True)
    require(j == n and pending is None, "Unfinished forecasts")
    archive(folder/"live.npy", live.cpu().numpy(), False)
    np.savez(folder/"training.npz", chosen=chosen, active=active, scores=scores,
             writes=writes, losses=losses.cpu().numpy())


def main(spec, number):
    parser = argparse.ArgumentParser(description=spec.__doc__)
    parser.add_argument("stage", choices=("train", "eval", "check", "media"))
    for key in ("out", "vision", "discs", "prior"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--arm", choices=spec.ARMS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.stage == "train":
        if args.arm is None:
            parser.error("Training requires --arm")
        torch.use_deterministic_algorithms(True)
        with torch.cuda.stream(torch.cuda.Stream()):
            fit(args.out, args.arm, args.vision, args.discs, args.prior, spec)
    elif args.stage == "eval":
        import five_eval
        five_eval.evaluate(args.out, args.vision, args.workers, spec.ARMS, spec.SAVES, spec.load_weights)
    elif args.stage == "check":
        import livefive_check
        verifier = getattr(spec, "audit", livefive_check.audit)
        verifier(args.out, args.vision, args.discs, args.prior, args.workers,
                 args.replay, number)
    else:
        import livefive_media
        livefive_media.render(args.out, args.prior, spec=spec, number=number)


if __name__ == "__main__":
    if sys.argv[1:2] == ["compare"]:
        compare(*map(Path, sys.argv[2:]))
    else:
        main(sys.modules[__name__], 376)
