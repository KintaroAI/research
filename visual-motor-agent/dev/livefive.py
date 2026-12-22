"""Task 00387. Compete on forecasts actually issued before their targets arrived."""
import argparse
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
import torch

from correction_model import check_base
import five_train as base
from five_train import A, N, load_weights
from folio_eval import archive
from priming_audit import require

SEED = 324
FRAMES = "5d363c9716f2a59af185fa0a9da6b80045d40dd266a455c7f105f2ca8977e576"
STRIDE = 16
SAVES = (0, 500, 1000, 3000, 6000, 12000, 24000, 36000, 48000)
FULL = (0, 500, 24000, 48000)
ARMS = ("Greedy", "Quarter")
MEDIA_RULE = "Greedy chooses the lowest error. Quarter keeps the writer unless a challenger saves over 25%."


class Router:
    """The router knows the observed errors and its own previous choice only."""
    def __init__(self, arm):
        self.margin = base.MARGINS[arm]
        self.previous = None

    def observe(self, costs):
        self.previous = base.choose(costs, self.previous, self.margin)
        return self.previous

    def write(self):
        return self.previous


def times(length, stride):
    require(stride >= 8 and length >= 32, "Invalid forecast schedule")
    return np.arange(32, length+1, stride, dtype=np.int64)


@torch.inference_mode()
def issue(codec, trainers, history):
    require(history.shape == (1, 24, 64, 64), "Expected 24 observations")
    z = codec.codes(history)
    # Explicitly materialize each output so subsequent updates cannot change it.
    return tuple(torch.stack(parts) for parts in zip(*(
        A.predict(codec, t.bank.slots[0], z) for t in trainers), strict=True))


@torch.inference_mode()
def measure(codec, pending, target):
    require(target.shape == (1, 8, 64, 64), "Expected eight observed outcomes")
    z = codec.codes(target)
    return torch.stack([A.costs(y, p, z, target)[0] for y, p in zip(*pending, strict=True)]).cpu().numpy()


def inputs(prior, spec):
    # No other part of the training process reads the movie directory.
    x = np.load(prior/"frames.npy", allow_pickle=False)
    require(x.shape == (spec.SAVES[-1], 64, 64) and x.dtype == np.uint8
            and hashlib.sha256(x).hexdigest() == spec.FRAMES, "Incorrect stream")
    return torch.from_numpy(x).cuda()


def prepare(out, arm, spec, codec, source):
    folder = out/arm
    folder.mkdir(parents=True, exist_ok=False)
    for part in ("weights", "moments"):
        (folder/part).mkdir()
    info = dict(arm=arm, source=source, seed=spec.SEED, saves=spec.SAVES, n=N, stride=spec.STRIDE,
                base_sha256=A.shared_vision.SHA256, frames_sha256=spec.FRAMES,
                prior_updates=A.PRIOR, model=codec.cfg, lr=A.T.M.LR,
                torch=str(torch.__version__), cuda=torch.version.cuda, device=torch.cuda.get_device_name())
    archive(folder/"info.json", info, False)
    return folder


def fit(out, arm, vision, discs, prior, spec):
    frames = inputs(prior, spec)
    codec, trainers, source = A.initialize(vision, discs, N)
    visual = {k:v.cpu() for k, v in codec.state_dict().items()}
    folder = prepare(out, arm, spec, codec, source)
    route = spec.Router(arm)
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
            writer = route.write()
            require(writer in (incumbent, N), "Invalid learner")
            writes[t-32] = writer
            if writer < N:
                batch = frames[None, t-32:t]
                losses[t-32].copy_(trainers[writer].step(batch)[2:4])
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
    main(sys.modules[__name__], 372)
