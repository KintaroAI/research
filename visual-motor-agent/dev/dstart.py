"""Task 00383. Change only the order of the first two visits in vm-00367."""
import argparse
from pathlib import Path
import sys

import torch

import five_train as base

VISITS = (base.VISITS[1], base.VISITS[0], *base.VISITS[2:])
PLAN, SAVES = base.A.schedule(VISITS)
ARMS = base.ARMS
load_weights = base.load_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "eval", "check", "media"))
    for key in ("out", "vision", "discs", "tape"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    if args.stage == "train":
        if args.arm is None:
            parser.error("Training requires --arm")
        torch.use_deterministic_algorithms(True)
        with torch.cuda.stream(torch.cuda.Stream()):
            base.fit(args.out, args.arm, args.vision, args.discs, args.tape, visits=VISITS)
    elif args.stage == "eval":
        import five_eval
        five_eval.evaluate(args.out, args.vision, args.workers, ARMS, SAVES, load_weights)
    elif args.stage == "check":
        import five_check
        # Derive the schedule separately from the audit's original plan.
        old = five_check.VISITS
        five_check.audit(args.out, args.vision, args.discs, args.tape, args.workers, args.replay,
                         visits=(old[1], old[0], *old[2:]), late=24000)
    else:
        import five_media
        five_media.render(args.out, args.vision, args.discs, args.tape, spec=sys.modules[__name__],
                          number=368)


if __name__ == "__main__":
    main()
