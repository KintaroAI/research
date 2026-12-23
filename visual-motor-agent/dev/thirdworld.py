"""Task 00416. Introduce Breakout to two pretrained motion/letter predictors and a random peer."""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import cross_data
from folio_eval import archive
from newcomer import SEED, sample
from priming_audit import require
import recall_train
import shared_vision
from shift_train import checkpoint
import tencontest as T
from thirdworld_inputs import ORDER

NAMES = ("P1", "P2", "New")
SAVES = (0, 4000, 4500, 5000, *range(6000, 60001, 6000))
FULL = (0, 4000, 6000, 60000)
SOURCE = (
    (241, "Run", 972000, "e0bac0fc197b34fd6ca1651a0172bc9f863097c7a85f64c5b385cb41c451ea48"),
    (243, "Reverse", 12000, "93fe3c296b2d0c73a583542a92a312a0aa967cb065d6cf711826f13f1be832c7"),
)


def plans():
    trajectory = cross_data.schedule("Discs", False)
    reverse = recall_train.schedule("Reverse")[0]
    return trajectory[:1944], trajectory[:1920] + reverse[:24]


def starting_pair(discs, reverse):
    vectors, meta = [], {}
    for name, root, src, plan in zip(NAMES[:2], (discs, reverse), SOURCE, plans(), strict=True):
        number, subdir, tick, digest = src
        folder = root/subdir
        path = folder/f"{tick}.pt"
        require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, "Wrong parent file")
        state = checkpoint(folder, tick, "Pixels")
        worlds = [w for w, _ in plan]
        require(set(worlds) == set(ORDER[:2]) and state["updates"] == 469*len(plan) == 911736,
                "Incorrect training history")
        vector = state["weights"]
        vectors.append(vector)
        meta[name] = dict(experiment=number, checkpoint=f"{subdir}/{tick}.pt", file=digest,
                          weights=hashlib.sha256(vector.numpy()).hexdigest(),
                          ticks={w: 500*worlds.count(w) for w in ORDER},
                          updates=state["updates"])
    require(not torch.equal(*vectors), "Duplicate predictors")
    return torch.stack(vectors), meta


def initialize(vision, vectors, device="cuda", graph=True):
    codec = shared_vision.load(device, folder=vision)
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(SEED).get_state())
        template = T.C.L.Model(codec.cfg).predictor.to(device).eval().requires_grad_(False)
    bank = T.M.Bank(template, len(NAMES), 2)
    bank.rows[:2, 0].copy_(vectors)
    require(not bank.steps.any() and not bank.rows[:, 1:].any(), "Expected fresh optimizers")
    return T.Pair(codec, template, bank, graph=graph)


def train(out, vision, discs, reverse):
    vectors, parents = starting_pair(discs, reverse)
    tape = out/"stream"
    meta = json.loads((tape/"inputs.json").read_text())
    require(meta["order"] == list(ORDER) and meta["visits"] == 30 and meta["visit_ticks"] == 2000,
            "Unexpected world order")
    archive(out/"parents.json", dict(parents=parents, new_seed=SEED), False)
    print(parents, flush=True)
    T.fit(out, vision, tape, name="Mixed", saves=SAVES, full=FULL, seed=SEED,
          initialize_pair=partial(initialize, vectors=vectors), sample=sample)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("out", "vision", "discs", "reverse"):
        parser.add_argument("--"+field, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(parser.parse_args()))
