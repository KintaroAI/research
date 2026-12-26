"""Task 00463. Continue vm447 with 500,000 maze observations and no optimizer reset."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from correction_model import check_base
import eight
from eightlong_train import restore, state_at
import mazecursor as maze
from priming_audit import require
from ratecontrol_check import manifest, verified
from stream_live import save

PARENT = "f45c2f9f950735bad8c4f88d4fc8f992b9b1789f84a36f9064e900e7dfdd9e44"
START, STOP = 500000, 1000000
CHECKS = tuple(range(START, STOP+1, 100000))
SAVES = (START+500, *CHECKS[1:])
AUDIT = sorted({*range(START+1, START+33), STOP-1, STOP, START+499, START+500,
                STOP-500, STOP-499, *(t+1 for t in SAVES if t < STOP), *CHECKS[1:]})


def source(parent):
    files = manifest(parent, PARENT)

    def path(name):
        return verified(parent, files, "demo/"+name)

    cfg = json.loads(path("config.json").read_text())
    require(cfg["stop"] == START and cfg["rate"] == eight.RATE["demo"] and
            cfg["vision"] == eight.VISION and cfg["original"] == eight.RANDOM, "Wrong parent")
    with np.load(path("optimizer/500000.npz"), allow_pickle=False) as saved:
        state = dict(saved)
    weights = np.load(path("weights/500000.npy"), allow_pickle=False)
    np.testing.assert_array_equal(state["weights"], weights, strict=True)
    require(int(state["steps"]) == START-7, "Bad clock")
    with np.load(path("stream.npz"), allow_pickle=False) as stream:
        tail = {k: stream[k][-31:].copy() for k in ("after", "actions", "lights")}
    video = np.stack([eight.frame(row, a, l) for row, a, l in
                      zip(tail["after"], tail["actions"], tail["lights"], strict=True)])
    with np.load(path("audit.npz"), allow_pickle=False) as audit:
        require(int(audit["ticks"][-1]) == START, "Missing parent window")
        np.testing.assert_array_equal(audit["windows"][-1, 1:], video, strict=True)
    return state, video, tail["after"][-1]


def snapshot(folder, model, tick):
    data = state_at(model, tick)
    for name in ("optimizer", "weights"):
        if name == "weights" and tick not in SAVES:
            continue
        final = folder/name/(str(tick)+(".npz" if name == "optimizer" else ".npy"))
        temp = final.with_suffix(".pending")
        with temp.open("xb") as file:
            if name == "weights":
                np.save(file, data["weights"], allow_pickle=False)
            else:
                np.savez(file, **data)
        temp.rename(final)


def train(out, parent, vision):
    state, tail, last = source(parent)
    print("Matched 500k state and 31 frames across the boundary", last, flush=True)
    folder = out/"demo"
    (folder/"weights").mkdir(parents=True)
    (folder/"optimizer").mkdir()
    cases, reserved = maze.held_layouts()
    save(out/"probes.npz", maze.probes(cases))
    print("Reserved", len(reserved), "test and history wall patterns", flush=True)
    data = maze.stream(last, STOP-START, reserved)
    save(folder/"stream.npz", data)
    print("New stream", len(data["actions"]), "clicks", data["hit"].sum(),
          "blocked examples", data["failed"].sum(), flush=True)
    video = np.concatenate((tail, maze.render(data)))
    model = restore(vision, state, START)
    restored = state_at(model, START)
    for key in state:
        np.testing.assert_array_equal(restored[key], state[key], strict=True)
    original = {k: v.detach().cpu().clone() for k, v in model.codec.state_dict().items()}
    info = dict(start=START, stop=STOP, parent=PARENT, original=eight.RANDOM, rate=eight.RATE["demo"],
                vision=eight.VISION, world=maze.WORLD, light=maze.LIGHT, held=maze.HELD,
                held_light=maze.HELD_LIGHT, video=hashlib.sha256(video).hexdigest(),
                device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda)
    (folder/"config.json").write_text(json.dumps(info, indent=2)+"\n")
    film = torch.from_numpy(video).cuda()
    losses = torch.empty((STOP-START, 2), device="cuda")
    windows = []
    started = time.monotonic()
    for i in range(STOP-START):
        t = START+i+1
        # Only the 31 most recent outcomes and this new outcome enter the training window.
        measurements = model.step(film[None, i:i+32])
        losses[i].copy_(measurements[:2])
        if t in AUDIT:
            windows.append(model.batch[0].cpu().numpy())
        if t in SAVES or t == STOP-500:
            require(model.count == i+1, "Skipped or duplicated update")
            snapshot(folder, model, t)
        if t % 5000 == 0 or t == START+500:
            recent = losses[i-499:i+1].mean(0).tolist()
            require(np.isfinite(recent).all(), "Nonfinite objective")
            print("demo", t, "updates", t-7, "recent losses", *recent,
                  "seconds", round(time.monotonic()-started, 2), flush=True)
    check_base(model.codec, original)
    require(torch.isfinite(losses).all(), "Nonfinite training loss")
    np.save(folder/"losses.npy", losses.cpu().numpy(), allow_pickle=False)
    save(folder/"audit.npz", dict(ticks=np.array(AUDIT), windows=np.stack(windows)))
    print("Unchanged vision, new updates", model.count, "total updates", STOP-7, flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    for field in ("out", "parent", "vision"):
        args.add_argument("--"+field, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(args.parse_args()))
