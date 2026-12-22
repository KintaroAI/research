"""Tasks 00289–00290. Run the same controller and scoring pipeline on clustered feedback with an extra visual channel."""
import argparse
from pathlib import Path

from bursts_data import test_noise
from band_data import ARMS, POLICIES
from band_model import Router, follow
import numpy as np
import confirm_eval
import confirm_scores
import confirm_train
from stream_model import TIMES


NAMES = tuple(f"{arm}{suffix}_{t}" for t in TIMES
              for arm in POLICIES for suffix in ("", "Noisy"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    steps = parser.add_subparsers(dest="step", required=True)
    for name in ("train", "evaluate"):
        task = steps.add_parser(name)
        task.add_argument("--wins", type=int, choices=(2,3), default=2)
        for key in ("source", "cache", "vision"):
            task.add_argument("--"+key, type=Path, required=True)
    steps.add_parser("score")
    args = parser.parse_args()
    if args.step == "score":
        confirm_scores.tables(args.out, names=NAMES)
        return

    import torch
    torch.use_deterministic_algorithms(True)
    with np.load(args.cache/"band.npz") as data:
        strips = dict(zip(ARMS,data["live" if args.step == "train" else "test"],strict=True))
    if args.step == "train":
        routers = {name:Router(pixels,name != "Four",wins=args.wins) for name,pixels in strips.items()}
        with torch.cuda.stream(torch.cuda.Stream()):
            confirm_train.train(args.out, args.source, args.cache, args.vision, policies=POLICIES,
                                routers=routers)
    else:
        def route(name, *inputs):
            return follow(strips[name],name != "Four",*inputs,wins=args.wins)

        confirm_eval.evaluate(args.out, args.source, args.cache, args.vision,
                              policies=POLICIES, test_mask=test_noise(), controller=route)


if __name__ == "__main__":
    main()
