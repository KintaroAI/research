"""Task 00415. Four multiworld predictors and one newcomer, competing for two updates."""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from folio_eval import archive
from priming_audit import require
import shared_vision
import tencontest as T
from tencontest_eval import weights

NAMES = ("T4", "T6", "T8", "T10", "New")
WORLDS = ("Discs", "Breakout", "A")
PARENTS = (3, 5, 7, 9)  # Zero-based rows in vm-00391.
MANIFEST = "6a30d8a509764461c58a7b46152ebaf5625e367fd1944a00c48b3bce3cf78ec7"
SEED = 41501
SAVES = tuple(range(0, 60001, 6000))
FULL = (0, 6000, 60000)


def exposure(writes):
    """Count the parent updates that unambiguously belong to each world."""
    require(writes.shape == (999969, 2) and writes.dtype == np.uint8 and (writes < 10).all()
            and (writes[:, 0] != writes[:, 1]).all(), "Invalid pretraining trace")
    stop = np.arange(31, 1000000)
    world = np.where(stop % 2000 >= 31, stop//2000 % 3, 3)
    counts = np.stack([np.bincount(writes[world == k].ravel(), minlength=10)
                       for k in range(4)], axis=1)
    require((counts[list(PARENTS), :3] > 0).all(), "Missing pretraining world")
    return counts


def pretrained(root, tape):
    raw = (root/"SHA256RESULT").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == MANIFEST, "Expected vm-00391")
    files = {name: digest for digest, name in
             (line.split("  ", 1) for line in raw.decode().splitlines())}

    def verified(name):
        p = root/name
        with p.open("rb") as file:
            require(hashlib.file_digest(file, "sha256").hexdigest() == files[name], name)
        return p

    stream = json.loads(verified("stream/inputs.json").read_text())
    info = json.loads(verified("Cold/info.json").read_text())
    new = json.loads((tape/"inputs.json").read_text())
    require(stream["order"] == new["order"] == list(WORLDS)
            and stream["ticks"] == 1000000 and stream["visits"] == 500
            and stream["visit_ticks"] == new["visit_ticks"] == 2000
            and new["visits"] == 30 and new["ticks"] == SAVES[-1]
            and stream["sha256"] == info["frames_sha256"]
            and info["base_sha256"] == shared_vision.SHA256, "Unexpected parent life")
    for w in WORLDS[:2]:
        require(stream[w]["env"] == new[w]["env"]
                and {q["seed"] for q in stream[w]["batches"]}.isdisjoint(
                    q["seed"] for q in new[w]["batches"]), "Unexpected motion source")
    require(new["A"]["seed_prefix"] == stream["A"]["seed_prefix"]
            and new["A"]["ticks_per_board"] == stream["A"]["ticks_per_board"]
            and new["A"]["first"] >= stream["A"]["first"]+stream["A"]["boards"],
            "Unexpected A source")
    final = json.loads(verified("Cold/state_1000000.json").read_text())
    with np.load(verified("Cold/training.npz"), allow_pickle=False) as log:
        counts = exposure(log["writes"])
    require(counts.sum(1).tolist() == final["steps"], "Pretraining clocks")
    vectors, source = [], {}
    for i, name in zip(PARENTS, NAMES[:-1], strict=True):
        key = final["weights"][i]
        verified(f"Cold/weights/{key}.npy")
        vectors.append(weights(root/"Cold", key))
        source[name] = dict(sha256=key, counts=dict(zip((*WORLDS, "mixed"), counts[i].tolist())))
    return vectors, source


def initialize(vision, vectors, device="cuda", graph=True):
    codec = shared_vision.load(device, folder=vision)
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(SEED).get_state())
        template = T.C.L.Model(codec.cfg).predictor.to(device).eval().requires_grad_(False)
    bank = T.M.Bank(template, len(NAMES), 2)
    bank.rows[:-1, 0].copy_(torch.from_numpy(np.stack(vectors)))
    require(len(vectors) == 4 and not bank.steps.any() and not bank.rows[:, 1:].any(),
            "Expected four parents and fresh optimizers")
    return T.Pair(codec, template, bank, graph=graph)


def sample(origins):
    return np.flatnonzero((np.arange(len(origins)) % 10 == 0) | (origins % 2000 < 160)
                          | (origins % 2000 >= 1952))


def train(out, vision, bank):
    tape = out/"stream"
    vectors, source = pretrained(bank, tape)
    archive(out/"parents.json", dict(parents=source, manifest=MANIFEST, new_seed=SEED), False)
    print(source, flush=True)
    T.fit(out, vision, tape, name="Mixed", saves=SAVES, full=FULL, seed=SEED,
          initialize_pair=partial(initialize, vectors=vectors), sample=sample)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("out", "vision", "bank"):
        parser.add_argument("--"+field, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(parser.parse_args()))
