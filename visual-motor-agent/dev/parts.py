"""Task 00208. Compose fixed forecasts from two ages of one Ordinary model."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

import consolidation_eval as C
import worlds_eval as E


STEPS = (2000, 20000)
MODULES = ("eye", "predictor", "hand")
MASKS = ("FFF", "FUU", "UFU", "UUF", "FFU", "FUF", "UFF", "UUU")
PARTIAL = MASKS[1:-1]


def sources(previous, first, seed, step):
    if first not in C.ORDERS or seed not in (1, 2) or step not in STEPS:
        raise ValueError("Unexpected source")
    folder = previous / f"{first}_Ordinary_s{seed}"
    files = [folder / f"ckpt_{t:08d}.pt" for t in (0, step)]
    sums = dict(reversed(line.split()) for line in (previous / "SHA256RESULT").read_text().splitlines())
    result = []
    for file in files:
        with file.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if sums["./" + str(file.relative_to(previous))] != digest:
            raise ValueError(f"Wrong checkpoint {file}")
        result.append(digest)
    return result


def assign(live, old, mask):
    if mask not in MASKS or live.cfg != old.cfg:
        raise ValueError("Unexpected combination")
    if set(live.state_dict()) != set(old.state_dict()) or set(live._modules) != set(MODULES):
        raise ValueError("Expected the same three parts")
    for name, choice in zip(MODULES, mask, strict=True):
        if choice == "F":
            getattr(live, name).load_state_dict(getattr(old, name).state_dict())


def adapter(previous, first, mask, seed, step):
    sources(previous, first, seed, step)
    old = C.adapter(previous, first, "Before", seed, 0)
    live = C.adapter(previous, first, "Ordinary", seed, step)
    assign(live.model, old.model, mask)
    old.close()
    return live


def records(out, previous, first, mask, seed, step, domain, marks, hashes):
    if mask not in MASKS:
        raise ValueError("Unknown mask")
    if mask in ("FFF", "UUU"):
        arm, age = ("Before", 0) if mask == "FFF" else ("Ordinary", step)
        yield from C.records(previous, first, domain, arm, seed, age, marks)
        return
    for name, exam_seed in E.EXAMS.items():
        path = out / "exams" / domain / name / f"{first}_{mask}_s{seed}_{step}"
        meta = dict(first=first, mask=mask, training_seed=seed, step=step, domain=domain,
                    exam=name, seed=exam_seed, starts=256, ticks=list(E.TICKS),
                    batch=E.BATCH, frames=marks[domain][name], weights=hashes)
        yield path, meta


def score(out, previous, first, seed, mask, marks):
    if mask not in PARTIAL:
        raise ValueError("The unchanged references are read directly")
    exams = {}
    for step in STEPS:
        hashes = sources(previous, first, seed, step)
        model = adapter(previous, first, mask, seed, step)
        for d in E.DOMAINS:
            for path, meta in records(out, previous, first, mask, seed, step, d, marks, hashes):
                if E.complete(path, meta):
                    continue
                name = meta["exam"]
                if (d, name) not in exams:
                    exam = E.exam_for(C.env(d), name)
                    if E.fingerprint(exam) != meta["frames"] or len(exam.regular()[0]) != 256:
                        raise ValueError(f"Unexpected recording {d} {name}")
                    exams[d, name] = exam
                raw = E.score(model, exams[d, name])
                row = E.measure(raw, d)
                E.save(path, raw, dict(meta, held={k: row[k] for k in E.KINDS[d]}))
                print(path.name, d, name, flush=True)
        model.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--mixed", type=Path, required=True)
    parser.add_argument("--first", choices=C.ORDERS, required=True)
    parser.add_argument("--mask", choices=PARTIAL, required=True)
    parser.add_argument("--seed", type=int, choices=(1, 2), required=True)
    args = parser.parse_args()
    score(args.out, args.previous, args.first, args.seed, args.mask, C.marks(args.mixed))
