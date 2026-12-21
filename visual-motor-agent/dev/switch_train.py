"""Schedule fixed-length episodes of either direction with the vm-00226 predictor."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import shift_data as D
import shift_train


@dataclass(frozen=True)
class Schedule:
    directions: str
    saves: tuple
    name: str
    interleave: bool = False

    def first(self, index):
        if not 0 <= index < len(self.directions):
            raise ValueError("Unregistered episode")
        return np.random.default_rng([241, 1, index]).permutation(16).astype(np.uint8)

    def episode(self, index):
        first = self.first(index)
        sign = {"R": 1, "L": -1}[self.directions[index]]
        turns = sign * (np.arange(D.LENGTH) // D.AGE)
        return first[(np.arange(16) - turns[:, None]) % 16]

    def check(self):
        if (set(self.directions) != {"R", "L"} or not self.name.strip()
                or len(self.saves) < 3 or self.saves != tuple(sorted(set(self.saves)))
                or self.saves[0] != 0 or self.saves[-1] != D.LENGTH*len(self.directions)
                or any(t % D.LENGTH for t in self.saves)):
            raise ValueError("Invalid direction schedule or checkpoint")
        if self.interleave and (self.directions != "RL" * (len(self.directions)//2)
                                or any(t % (2*D.LENGTH) for t in self.saves)):
            raise ValueError("Interleaving requires complete pairs of right and left episodes")
        boards = [self.first(i) for i in range(len(self.directions))]
        boards.extend(D.exam("right")["history"][0, :, -1])
        if len({np.roll(b, -int(b.argmin())).tobytes() for b in boards}) != len(boards):
            raise ValueError("Overlapping training or evaluation rotations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vision", type=Path, required=True)
    parser.add_argument("--name")
    parser.add_argument("--directions")
    parser.add_argument("--saves")
    parser.add_argument("--interleave", action="store_true")
    parser.add_argument("--memory", action="store_true", help="Consolidate after each AdamW update")
    parser.add_argument("--parity", action="store_true", help="Check the first 32 updates without training a run")
    args = parser.parse_args()
    schedule = None
    if not args.parity or any((args.name, args.directions, args.saves, args.interleave)):
        if not all((args.name, args.directions, args.saves)):
            parser.error("Pass --name, --directions and --saves together")
        schedule = Schedule(args.directions, tuple(map(int, args.saves.split(","))), args.name, args.interleave)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.parity:
            shift_train.parity("Pixels", args.vision, None, schedule=schedule, memory=args.memory)
        else:
            shift_train.train(args.out, "Pixels", args.vision, None, schedule=schedule, memory=args.memory)
