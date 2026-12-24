"""Task 00419. A million ticks with random writes or a lower dense learning rate."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from challenge_bank import archive as arrays
from correction_model import check_base
from five_train import store
from folio_eval import archive
from folio_train import initial
from priming_audit import require
import salience as S
from salience import K, WIDTH, SEED
import shared_vision
from shift_train import checkpoint
from thirdworld import SOURCE
from thirdworld_check import INITIAL

ARMS = ("Random", "Dense")
END = 1_000_000
SAVES = tuple(sorted({*S.SAVES, *range(120000, 960001, 60000),
                      *(t-d for t in range(240000, 960001, 240000) for d in (4000, 2000)),
                      *range(978000, END+1, 2000)}))
AUDIT = (*S.AUDIT, 60001, 996000, 996001, END)
RATES = {"Random": 3e-5, "Dense": 9.21758757463284e-6}
PILOT = "a6ab9c9a44aecd6f9cf56a2370c432163c74c2c74aae00f8a922530198da0701"
MILLION = "b69037cdd0ae3c1e8c8b2d3b295041321944b552d2f24daad30a751c90045b51"
FRAMES = "c8067a13fb8cc573e5f56a849ac40d2344e3402d2bbc60b64f7216c07ffb8450"


def manifest(root, digest):
    raw = (root/"SHA256RESULT").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, "Wrong source manifest")
    return {name: key for key, name in (row.split("  ", 1) for row in raw.decode().splitlines())}


def inputs(discs, million, pilot):
    old = manifest(pilot, PILOT)
    raw = (pilot/"movement.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == old["movement.json"], "Wrong calibration data")
    movement = json.loads(raw)
    rate = RATES["Random"]*movement["Random"]["first_visit"]/movement["Dense"]["first_visit"]
    require(abs(rate-RATES["Dense"]) < 1.e-17, "Wrong pilot-derived rate")
    return source_data(discs, million)


def source_data(discs, million):
    """Authenticate P1 and the original vm-00402 recording before using either."""
    _, run, tick, digest = SOURCE[0]
    require(hashlib.sha256((discs/run/f"{tick}.pt").read_bytes()).hexdigest() == digest,
            "Different P1 file")
    state = checkpoint(discs/run, tick, "Pixels")
    weights = state["weights"]
    require(state["updates"] == 911736 and hashlib.sha256(weights.numpy()).hexdigest() == INITIAL[0],
            "Unexpected starting predictor")
    files = manifest(million, MILLION)
    path = million/"stream/frames.npy"
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == files["stream/frames.npy"],
                "Changed recording")
    frames = np.load(path, mmap_mode="c", allow_pickle=False)
    require(frames.shape == (END, 64, 64) and frames.dtype == np.uint8
            and hashlib.sha256(frames).hexdigest() == FRAMES
            and hashlib.sha256(frames[:60000]).hexdigest() == S.FRAMES, "Wrong stream")
    return weights, torch.from_numpy(frames)


def snapshot(folder, tick, opt, k, *, saves=None, audit=None):
    saves = SAVES if saves is None else saves
    audit = AUDIT if audit is None else audit
    w = opt.weights.cpu().numpy()
    steps = opt.steps.cpu().numpy()
    mask = np.packbits(opt.mask.cpu().numpy())
    require(np.isfinite(w).all() and steps.dtype == np.int32 and steps.min() >= 0
            and steps.max() <= max(0, tick-31) and steps.sum() == max(0, tick-31)*k,
            "Invalid predictor or optimizer clocks")
    if tick in audit:
        arrays(folder/"optimizer"/f"{tick}.npz", weights=w, m=opt.m.cpu().numpy(),
               v=opt.v.cpu().numpy(), steps=steps, mask=mask, rng=torch.cuda.get_rng_state().numpy())
    if tick in saves:
        key = store(folder/"weights", w)
        # An ordinary clock crosses 65535 just after the short pilot. Keep all 32 bits.
        tmp = folder/"clocks"/f"{tick}.pending"
        with tmp.open("xb") as f:
            np.savez_compressed(f, steps=steps)
        tmp.rename(tmp.with_suffix(".npz"))
        if tick:
            S.save_npy(folder/"masks"/f"{tick}.npy", mask)
        state = dict(tick=tick, steps=max(0, tick-31), weights=key,
                     mask=hashlib.sha256(mask).hexdigest() if tick else None)
        archive(folder/f"state_{tick}.json", state, False)


def run(out, arm, vision, discs, million, pilot, *, name=None, random_k=None):
    name = name or arm
    k = WIDTH if arm == "Dense" else K
    if random_k is not None:
        require(arm == "Random" and 0 < random_k < WIDTH, "Invalid random update budget")
        k = random_k
    parent, tape = inputs(discs, million, pilot)
    fit(out, name, vision, parent, tape, arm, k, RATES[arm], SAVES, AUDIT, FRAMES,
        dict(pilot=PILOT, million=MILLION))


def fit(out, name, vision, parent, tape, arm, k, lr, saves, audit, digest, provenance):
    """Same sliding-window online learner for any verified tape and save schedule."""
    require(len(tape) == saves[-1] and saves[0] == 0 and 31 in audit, "Wrong tape schedule")
    folder = out/name
    folder.mkdir(parents=True)
    for part in ("optimizer", "weights", "clocks", "masks"):
        (folder/part).mkdir()
    frames = tape.cuda()
    codec, net = initial(vision, "cuda")
    frozen = {key: x.cpu().clone() for key, x in codec.state_dict().items()}
    learner = S.Trainer(codec, net, parent.cuda().clone(), arm, lr=lr, k=k)
    torch.cuda.manual_seed(SEED)
    info = dict(arm=name, seed=SEED, initial=INITIAL[0], model=codec.cfg, lr=lr,
                steps=saves, k=k, width=WIDTH, frames_sha256=digest, base_sha256=shared_vision.SHA256,
                device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda,
                **provenance)
    archive(folder/"info.json", info, False)
    print(name, info, flush=True)
    snapshot(folder, 0, learner.opt, k, saves=saves, audit=audit)
    snapshot(folder, 31, learner.opt, k, saves=saves, audit=audit)
    rows = torch.empty((len(frames)-31, 6), device="cuda")
    started = time.monotonic()
    for t in range(32, len(tape)+1):
        rows[t-32].copy_(learner.step(frames[None, t-32:t]))
        if t in saves or t in audit:
            snapshot(folder, t, learner.opt, k, saves=saves, audit=audit)
        if t % 2000 == 0:
            check_base(codec, frozen)
            group = rows[max(0, t-2031):t-31]
            require(torch.isfinite(group).all() and (group[:, 2] == k).all()
                    and (group[:, 4] >= group[:, 5]).all(), "Invalid mask or loss")
            print(name, t, "steps", learner.count, "seconds", round(time.monotonic()-started, 2),
                  flush=True)
    data = rows.cpu().numpy()
    arrays(folder/"trace.npz", losses=data[:, :2], counts=data[:, 2].astype(np.int32),
           overlap=data[:, 3].astype(np.int32), chosen_min=data[:, 4], skipped_max=data[:, 5])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "million", "pilot"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(**vars(parser.parse_args()))
