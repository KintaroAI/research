"""Task 00447. Extend practice, carry the student, optimizer and teacher into 500k moves."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from challenge_bank import archive as arrays
from correction_model import check_base
from cursor_train import LR, digest
from cursorblock_train import interact
from cursorcold_train import create
from cursorstretch import ARMS, AUDIT, DEMOS, DEMO_AUDIT, END, PARENT, PLAY, PULSE, START
from cursorstretch_examples import EXPECTED, batch, validate
from folio_eval import archive
from priming_audit import require
from ratecontrol_check import manifest, verified
import shared_vision
import square_world as squares

CHUNK = 25000


def source(folder, arm, age, parent=None):
    files = manifest(parent, PARENT) if parent is not None else None

    def src(name):
        if files is None:
            return folder/name
        return verified(parent, files, f"demos/{arm}/{name}")

    info = json.loads(src("info.json").read_text())
    require(info["arm"] == arm and info["number"] == (431 if files else 432) and
            info["clock"] == age and info["lr"] == LR and info["vision"] == shared_vision.SHA256,
            "Wrong demonstration checkpoint")
    path = src(f"optimizer/{age}.npz")
    with np.load(path, allow_pickle=False) as f:
        state = dict(f)
    require(state["steps"].item() == age, "Wrong Adam clock")
    np.testing.assert_array_equal(state["weights"], np.load(src(f"weights/{age}.npy"),
                                                          allow_pickle=False), strict=True)
    ref = None
    if arm != "Control":
        ref = np.load(src(f"teacher/{age}.npy"), allow_pickle=False)
    return state, ref, digest(path.read_bytes())


def save(folder, model, t):
    """Practice uses absolute demonstration counts, including the authenticated prefix."""
    opt = model.opt
    require(model.count == t-START and (opt.steps == t).all() and opt.mask.all(),
            "Expected one additional dense update per decision")
    w = opt.weights.cpu().numpy()
    require(np.isfinite(w).all(), "Nonfinite student")
    if model.teacher:
        model.teacher.save(folder, t)
    if t in DEMO_AUDIT or t == START+PULSE:
        path = folder/"pulse.npz" if t == START+PULSE else folder/f"optimizer/{t}.npz"
        arrays(path, weights=w, m=opt.m.cpu().numpy(), v=opt.v.cpu().numpy(), steps=np.int64(t))
    if t in DEMOS:
        archive(folder/f"weights/{t}.npy", w, False)
        archive(folder/f"state_{t}.json", dict(tick=t, sha256=digest(w)), False)


def extend(out, parent, vision, arm):
    state, ref, _ = source(parent/"demos"/arm, arm, START, parent)
    with np.load(out/"demos.npz", allow_pickle=False) as demos:
        teach, blocks = demos["teach"], demos["blocks"]
    lights = squares.lights(END, squares.LIGHT_SEED)
    hits = validate(teach, blocks, lights).tolist()
    model = create(vision, arm, state, ref, n=END)
    model.opt.lr = LR
    teacher = model.teacher
    if teacher:
        # The original Ramp already reached full strength at demonstration 20,000.
        require(not teacher.ramp and teacher.audit == PULSE, "Unexpected schedule reset")
        teacher.saves = (*DEMOS, *DEMO_AUDIT, START+PULSE)
    frozen = {k: v.cpu().clone() for k, v in model.codec.state_dict().items()}
    errors = torch.empty((END, 3), device="cuda")
    prev = verified(parent, manifest(parent, PARENT), f"demos/{arm}/stream.npz")
    with np.load(prev, allow_pickle=False) as data:
        errors[:START].copy_(torch.from_numpy(data["errors"]))
        if teacher:
            teacher.losses[:START].copy_(torch.from_numpy(data["teacher_loss"]))
            teacher.penalties[:START].copy_(torch.from_numpy(data["penalty"]))
    folder = out/"demos"/arm
    (folder/"weights").mkdir(parents=True)
    (folder/"optimizer").mkdir()
    save(folder, model, START)
    print(arm, "resumed with student, Adam and any moving teacher at", START, flush=True)
    started = time.monotonic()
    for lo in range(START, END, CHUNK):
        hi = min(lo+CHUNK, END)
        bank, pos = batch(teach, blocks, lights, lo, hi)
        frames, index = torch.from_numpy(bank).cuda(), torch.from_numpy(pos).cuda()
        del bank, pos
        for i in range(lo, hi):
            t = i+1
            if teacher:
                teacher.confirm(t, hits[i])
            window = frames.index_select(0, index[i-lo]).unsqueeze(0)
            errors[i].copy_(model.step(window))
            if teacher:
                teacher.record(i)
            if t in DEMOS or t in DEMO_AUDIT or (teacher and t == START+PULSE):
                check_base(model.codec, frozen)
                save(folder, model, t)
            if t % 5000 == 0 or t in (START+1, START+PULSE, START+500):
                require(torch.isfinite(errors[lo:t]).all(), "Nonfinite practice error")
                print(arm, t, "demonstrations, seconds", round(time.monotonic()-started, 2), flush=True)
        del frames, index
    extra, settings = {}, {}
    if teacher:
        require(teacher.until <= END, "Discount crosses into autonomous play")
        extra.update(teacher_loss=teacher.losses.cpu().numpy(), penalty=teacher.penalties.cpu().numpy())
        settings.update(teacher_rate=teacher.rate, penalty=teacher.base_penalty,
                        hit_penalty=teacher.hit_penalty, length=teacher.length)
    arrays(folder/"stream.npz", errors=errors.cpu().numpy(), **extra)
    archive(folder/"info.json", dict(number=432, arm=arm, parent=PARENT, vision=shared_vision.SHA256,
            device=torch.cuda.get_device_name(), ticks=list(DEMOS), updates=model.count,
            clock=END, seed=23301, light_seed=squares.LIGHT_SEED, lr=LR, **EXPECTED, **settings), False)


def play(out, vision, arm):
    state, ref, previous = source(out/"demos"/arm, arm, END)
    model = create(vision, arm, state, ref, n=END)
    if model.teacher:
        model.teacher.saves = (*PLAY, *AUDIT)
    interact(out, model, arm, number=432, parent_hash=previous, teacher=model.teacher,
             start=END, ticks=PLAY, audit=AUDIT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "practice", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--phase", choices=("demos", "play"), required=True)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Use the experiment card")
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.phase == "demos":
            extend(args.out, args.parent, args.vision, args.arm)
        else:
            play(args.out, args.vision, args.arm)
