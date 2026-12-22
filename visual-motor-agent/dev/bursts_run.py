"""Task 00288. Run the same controller and scoring pipeline on clustered feedback."""
import argparse
from pathlib import Path

from bursts_data import REQUIRED, test_noise
import confirm_eval
import confirm_scores
import confirm_train
from stream_model import TIMES


NAMES = tuple(f"{arm}{suffix}_{t}" for t in TIMES
              for arm in REQUIRED for suffix in ("", "Noisy"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    steps = parser.add_subparsers(dest="step", required=True)
    for name in ("train", "evaluate"):
        task = steps.add_parser(name)
        for key in ("source", "cache", "vision"):
            task.add_argument("--"+key, type=Path, required=True)
    steps.add_parser("score")
    args = parser.parse_args()
    if args.step == "score":
        confirm_scores.tables(args.out, names=NAMES)
        return

    import torch
    torch.use_deterministic_algorithms(True)
    if args.step == "train":
        with torch.cuda.stream(torch.cuda.Stream()):
            confirm_train.train(args.out, args.source, args.cache, args.vision, policies=REQUIRED)
    else:
        confirm_eval.evaluate(args.out, args.source, args.cache, args.vision,
                              policies=REQUIRED, test_mask=test_noise())


if __name__ == "__main__":
    main()
