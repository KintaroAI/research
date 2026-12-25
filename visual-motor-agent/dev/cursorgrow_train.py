"""Task 00450. Grow the 500k student and its own moving teacher before continuing practice."""
import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

from challenge_bank import archive as arrays
from correction_model import check_base
from cursor_train import LR, digest
from cursorcold_train import ColdTeacher
from cursorgrow import AUDIT, END, MEAN, PARENT, PREFIX, SEED, START, TICKS, WIDTH
from cursorpractice_train import BLOCK_SEED
from cursorstretch_examples import batch, validate
from cursorstretch_train import CHUNK
from cursorteach_train import Student
from deepgrowth import SEED as GROWTH_SEED, extend, original
from folio_eval import archive
from folio_train import initial
from priming_audit import require
from ratecontrol_check import manifest, verified
import shared_vision
import square_world as squares


def insert(old, added):
    """The output normalization remains last in all five vectors."""
    require(old.shape == added.shape == (WIDTH,) and old.dtype == added.dtype, "Bad vector")
    return torch.cat((old[:PREFIX], added, old[PREFIX:]))


def expand(state, ref, added):
    require(int(state["steps"]) == START, "Wrong demonstration age")
    require(not np.array_equal(ref, state["weights"]), "A separate teacher is required")
    result = {}
    for key in ("weights", "teacher", "m", "v", "steps"):
        if key == "steps":
            old = torch.full_like(added, START, dtype=torch.int32)
        else:
            old = torch.from_numpy(ref if key == "teacher" else state[key]).to(added.device)
        new = added if key in ("weights", "teacher") else torch.zeros_like(old)
        result[key] = insert(old, new)
        require(torch.equal(original(result[key]), old), "Lost inherited "+key)
    return result


def create(parent, vision):
    files = manifest(parent, PARENT)

    def src(key):
        return verified(parent, files, "demos/Ramp/"+key)

    info = json.loads(src("info.json").read_text())
    require(info["number"] == 432 and info["arm"] == "Ramp" and info["clock"] == START and
            info["lr"] == LR and info["vision"] == shared_vision.SHA256, "Wrong parent")
    with np.load(src(f"optimizer/{START}.npz"), allow_pickle=False) as f:
        state = dict(f)
    np.testing.assert_array_equal(state["weights"], np.load(src(f"weights/{START}.npy"),
                                                          allow_pickle=False), strict=True)
    ref = np.load(src(f"teacher/{START}.npy"), allow_pickle=False)
    codec, net = initial(vision, "cuda")
    extend(net, "cuda")
    added = parameters_to_vector(net.parameters()).detach()[PREFIX:PREFIX+WIDTH]
    grown = expand(state, ref, added)
    teacher = ColdTeacher("Ramp", copy.deepcopy(net), grown["teacher"], False, END-START)
    teacher.saves = (*TICKS, *AUDIT)
    require(teacher.ramp == 0 and teacher.base_penalty == MEAN and teacher.rate == .0001 and
            teacher.length == 0, "Teacher must continue the mature schedule")
    model = Student(codec, net, grown["weights"], "Dense", lr=LR, k=2*WIDTH)
    model.omit = False
    model.batch = model.batch.float()
    model.teacher = teacher
    for k in ("m", "v", "steps"):
        getattr(model.opt, k).copy_(grown[k])
    model.opt.mask.fill_(True)
    return model


def snapshot(folder, model, t):
    opt = model.opt
    require(model.count == t-START and opt.mask.all() and
            (original(opt.steps) == t).all() and (opt.steps[PREFIX:PREFIX+WIDTH] == t-START).all(),
            "Expected separate dense Adam ages for inherited and new blocks")
    w = opt.weights.cpu().numpy()
    require(np.isfinite(w).all(), "Nonfinite weights")
    model.teacher.save(folder, t)
    if t in AUDIT:
        arrays(folder/f"optimizer/{t}.npz", weights=w, m=opt.m.cpu().numpy(),
               v=opt.v.cpu().numpy(), steps=opt.steps.cpu().numpy())
    if t in TICKS:
        archive(folder/f"weights/{t}.npy", w, False)
        archive(folder/f"state_{t}.json", dict(tick=t, sha256=digest(w)), False)


def train(out, parent, vision):
    with np.load(out/"demos.npz", allow_pickle=False) as f:
        teach, blocks = f["teach"], f["blocks"]
    require(teach.shape == (END, 4) and blocks.shape == (END, 2), "Incomplete examples")
    lights = squares.lights(END, squares.LIGHT_SEED)
    validate(teach[:START], blocks[:START], lights[:START])
    require(digest(teach) == "15eeb92a33398c7131242d247eb7c94cbb3bcf04795f980204116f0e5b2ddad3"
            and digest(blocks) == "a6bfac934210fd0957ae6cb37430e07476f50511fe838b6718154f1722448880",
            "Wrong demonstration continuation")
    hits = (teach[:, 1] != teach[:, 2]).tolist()
    model = create(parent, vision)
    frozen = {k: v.cpu().clone() for k, v in model.codec.state_dict().items()}
    folder = out/"demos"/"Ramp"
    (folder/"weights").mkdir(parents=True)
    (folder/"optimizer").mkdir()
    errors = torch.empty((END-START, 3), device="cuda")
    teacher = model.teacher
    snapshot(folder, model, START)
    print("Resumed Ramp at", START, "with", model.opt.weights.numel(), "parameters", flush=True)
    began = time.monotonic()
    for lo in range(START, END, CHUNK):
        hi = min(lo+CHUNK, END)
        bank, pos = batch(teach, blocks, lights, lo, hi)
        frames, index = torch.from_numpy(bank).cuda(), torch.from_numpy(pos).cuda()
        del bank, pos
        for i in range(lo, hi):
            t = i+1
            teacher.confirm(t, hits[i])
            window = frames.index_select(0, index[i-lo]).unsqueeze(0)
            errors[i-START].copy_(model.step(window))
            teacher.record(i-START)
            if t in TICKS or t in AUDIT:
                check_base(model.codec, frozen)
                snapshot(folder, model, t)
            if t % 5000 == 0 or t in TICKS or t in AUDIT:
                require(torch.isfinite(errors[lo-START:t-START]).all(), "Nonfinite error")
                print(t, "demonstrations, additional", t-START, "seconds",
                      round(time.monotonic()-began, 2), flush=True)
        del frames, index
    arrays(folder/"stream.npz", errors=errors.cpu().numpy(), teacher_loss=teacher.losses.cpu().numpy(),
           penalty=teacher.penalties.cpu().numpy())
    archive(folder/"info.json", dict(number=435, arm="Ramp", parent=PARENT, vision=shared_vision.SHA256,
            device=torch.cuda.get_device_name(), ticks=list(TICKS), updates=model.count, clock=END,
            new_clock=END-START, seed=23301, growth_seed=GROWTH_SEED, demo_seed=SEED,
            light_seed=squares.LIGHT_SEED, block_seed=BLOCK_SEED, lr=LR, teacher_rate=teacher.rate,
            penalty=teacher.base_penalty, width=2*WIDTH, teach=digest(teach), blocks=digest(blocks),
            lights=digest(lights)), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "parent", "vision"):
        parser.add_argument("--"+key, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Use the vm-00432 card")
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(parser.parse_args()))
