"""Task 00385. Extend only the Discs visit to 480 episodes."""
import argparse
from pathlib import Path
import sys

import torch

import five_train as base

VISITS = (*base.VISITS[:2], ("Discs", 960, 480), *base.VISITS[3:])
PLAN, SAVES = base.A.schedule(VISITS)
ARMS = base.ARMS
load_weights = base.load_weights


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("train", "eval", "check", "media"))
    for key in ("out", "vision", "discs", "tape"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--replay", action="store_true")
    args = p.parse_args()
    if args.stage == "train":
        if args.arm is None:
            p.error("Training requires --arm")
        torch.use_deterministic_algorithms(True)
        with torch.cuda.stream(torch.cuda.Stream()):
            base.fit(args.out, args.arm, args.vision, args.discs, args.tape, visits=VISITS)
    elif args.stage == "eval":
        import five_eval
        five_eval.evaluate(args.out, args.vision, args.workers, ARMS, SAVES, load_weights)
    elif args.stage == "check":
        import five_check
        old = five_check.VISITS
        visits = (*old[:2], ("Discs", 960, 480), *old[3:])
        extra = (96000, 144000, 168000, 240000, 264000)
        ticks = sorted(set(five_check.schedule(visits)[1]).union(extra))
        five_check.audit(args.out, args.vision, args.discs, args.tape, args.workers, args.replay,
                         visits=visits, late=48000, ticks=ticks)
    else:
        import five_media
        five_media.render(args.out, args.vision, args.discs, args.tape, spec=sys.modules[__name__],
                          number=370)


if __name__ == "__main__":
    main()
