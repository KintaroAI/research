"""Task 00462. Continue vm445's uninterrupted stream, retaining all seven pending targets."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from correction_model import check_base
import eight
from priming_audit import require
from ratecontrol_check import manifest, verified
from salience import Trainer, WIDTH
from stream_live import save

PARENT = "9a4cc3db12e2a4b58adc18ecd78e72cc8490d0734c3a0e29fffb4f1bb8066e09"
START, STOP = 100000, 500000
CHECKS = tuple(range(START, STOP+1, 50000))
SAVES = (START+500, *CHECKS[1:])
AUDIT = sorted({*range(START+1, START+10), STOP-1, STOP, START+499, START+500,
                *(t+1 for t in SAVES if t < STOP), *(t for t in CHECKS[1:])})


def prefix(data, old, n=START):
    require(set(data) == set(old), "Changed demonstration fields")
    for key in data:
        np.testing.assert_array_equal(data[key][:n], old[key], strict=True, err_msg=key)


def source(parent):
    files = manifest(parent, PARENT)
    config = json.loads(verified(parent, files, "demo/config.json").read_text())
    require(config["n"] == START and config["rate"] == eight.RATE["demo"]
            and config["vision"] == eight.VISION and config["predictor"] == eight.RANDOM,
            "Wrong demonstration run")
    with np.load(verified(parent, files, "demo/optimizer/100000.npz"), allow_pickle=False) as old:
        state = dict(old)
    w = np.load(verified(parent, files, "demo/weights/100000.npy"), allow_pickle=False)
    np.testing.assert_array_equal(state["weights"], w, strict=True)
    return state, verified(parent, files, "demo/stream.npz")


def restore(vision, state, tick, device="cuda"):
    require(int(state["steps"]) == tick-7, "Wrong number of completed updates")
    for key in ("weights", "m", "v"):
        a = state[key]
        require(a.shape == (WIDTH,) and a.dtype == np.float32 and np.isfinite(a).all(),
                f"Invalid state {key}")
    require((state["v"] >= 0).all(), "Negative second moment")
    codec, net = eight.initial(vision, device)
    weights = torch.from_numpy(state["weights"]).to(device).clone()
    model = Trainer(codec, net, weights, "Dense", lr=eight.RATE["demo"], k=WIDTH)
    for k in ("m", "v"):
        getattr(model.opt, k).copy_(torch.from_numpy(state[k]))
    model.opt.steps.fill_(tick-7)
    model.opt.mask.fill_(True)
    return model


def state_at(model, tick):
    opt = model.opt
    require((opt.steps == tick-7).all() and opt.mask.all(), "Wrong Adam clocks or frozen parameters")
    values = {k: getattr(opt, k).cpu().numpy() for k in ("weights", "m", "v")}
    require(all(np.isfinite(v).all() for v in values.values()), "Nonfinite parameters or moments")
    return dict(**values, steps=np.int64(tick-7))


def snapshot(folder, model, tick):
    data = state_at(model, tick)
    with (folder/"optimizer"/f"{tick}.npz").open("xb") as file:
        np.savez(file, **data)
    if tick in SAVES:
        path = folder/"weights"/f"{tick}.npy"
        tmp = path.with_suffix(".pending")
        with tmp.open("xb") as file:
            np.save(file, data["weights"], allow_pickle=False)
        tmp.rename(path)


def train(out, parent, vision):
    state, stream = source(parent)
    print("Regenerating demonstrations and checking the parent prefix", flush=True)
    data, video = eight.demonstrations(STOP)
    with np.load(stream, allow_pickle=False) as old:
        prefix(data, old)
    print("Matched every demonstration and lamp through", START, flush=True)
    folder = out/"demo"
    (folder/"weights").mkdir(parents=True)
    (folder/"optimizer").mkdir()
    save(folder/"stream.npz", data)
    model = restore(vision, state, START)
    original = {k: v.detach().cpu().clone() for k, v in model.codec.state_dict().items()}
    restored = state_at(model, START)
    for key in state:
        np.testing.assert_array_equal(restored[key], state[key], strict=True)
    # The first new update uses observations 99970..100001 inclusive.
    info = dict(start=START, stop=STOP, parent=PARENT, original=eight.RANDOM, rate=eight.RATE["demo"],
                vision=eight.VISION, world=eight.WORLD["demo"], light=eight.LIGHT["demo"],
                video=hashlib.sha256(video).hexdigest(), device=torch.cuda.get_device_name(),
                torch=str(torch.__version__), cuda=torch.version.cuda)
    (folder/"config.json").write_text(json.dumps(info, indent=2)+"\n")
    film = torch.from_numpy(video).cuda()
    losses = torch.empty((STOP-START, 2), device="cuda")
    windows = []
    started = time.monotonic()
    for t in range(START+1, STOP+1):
        measurements = model.step(eight.complete(film, t)[None])
        losses[t-START-1].copy_(measurements[:2])
        if t in AUDIT:
            windows.append(model.batch[0].cpu().numpy())
        if t in SAVES or t == STOP-500:
            require(model.count == t-START, "Skipped or duplicated decision")
            snapshot(folder, model, t)
        if t % 5000 == 0 or t == START+500:
            recent = losses[t-START-500:t-START].mean(0).tolist()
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
        args.add_argument("--"+field, required=True, type=Path)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(args.parse_args()))
