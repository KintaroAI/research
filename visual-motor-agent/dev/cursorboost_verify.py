"""Tasks 00439 and 00443. Rebuild click times and audit Adam across the first rate change."""
import argparse
from pathlib import Path

import numpy as np
import torch

from cursorblock_audit import Table, check_prediction, state, window
from cursorblock_verify import (END, OPTIMIZER, R, TICKS, V, lights, optimizer, prior,
                                read_json, require, snapshots, stream)

PRACTICE = "3d0ea99abe9466444af071539495702d7a26fbc1a5003114e5152513a3024328"
BASE, HIGH, LOW = 3.e-6, 4.5e-6, 1.5e-6
PULSE = 20


def schedule(data, dip=False):
    """A successful click must have been executed on the target, including on turn 12."""
    c, g, _ = data["before"].T
    hits = (data["actions"] == b"C") & (c == g)
    R.exact(hits, data["after"][:, 1] != g, "success signals")
    # Count successes in a backward-looking window including this one. Overlap is binary.
    recent = np.convolve(hits.astype(np.int32), np.ones(4, np.int32))[:len(hits)]
    expected = np.where(recent > 0, LOW if dip else HIGH, BASE).astype(np.float32)
    R.exact(data["rates"], expected, "learning rates")
    return hits


def prefix(data, reference, first):
    """At the first hit the unmodified learner still supplies the forecasts and losses."""
    require(set(data) - {"rates"} == set(reference), "Different stream fields")
    for name in reference:
        R.exact(data[name][:first], reference[name][:first], "initial "+name)


def verify(folder, practice, files, initial, data, signals, dip=False):
    number = 428 if dip else 424
    pulse = dict(dip=LOW) if dip else dict(boost=HIGH)
    stream({k: v for k, v in data.items() if k != "rates"}, "Explorer", signals)
    _, saved = snapshots(folder, "Explorer", initial, number=number,
                         parent_hash=files["practice/optimizer/100000.npz"])
    optimizer(folder/"pulse.npz", PULSE)
    previous = read_json(R.verified(practice, files, "arms/Explorer/info.json"))
    require(read_json(folder/"info.json") == dict(previous, number=number, length=4, **pulse),
            "Expected only the click schedule to change")
    source = R.verified(practice, files, "arms/Explorer/optimizer/1.npz")
    require(saved[1] == optimizer(source, 1), "Different first update from vm-00423")
    changed = np.flatnonzero(data["rates"] != np.float32(BASE))
    require(changed.size, "No change to the learning rate")
    first = int(changed[0])+1
    with np.load(R.verified(practice, files, "arms/Explorer/stream.npz"), allow_pickle=False) as old:
        prefix(data, old, first)
    print("Verified", END, "decisions and updates, identical through decision", first,
          "before applying the changed rate. Verified", len(saved)+1, "Adam snapshots.", flush=True)


@torch.no_grad()
def advance(weights, m, v, gradient, rate):
    """Dense Adam in eager mode. Both bias correction factors round to one after 100k steps."""
    m = torch.lerp(m, gradient, .1)
    v = torch.addcmul(v*.999, gradient, gradient, value=.001)
    return weights - (float(rate)*m)/(v.sqrt()+1.e-8), m, v


def replay(folder, initial, data, signals, vision):
    torch.use_deterministic_algorithms(True)
    require("4090" in torch.cuda.get_device_name(), "Use the original training card")
    codec, net = V.initial(vision, "cuda")
    net.requires_grad_(True)
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    table = Table()
    rates = data["rates"]

    def snapshot(t):
        return state(folder/f"optimizer/{t}.npz", END+t)

    def observe(t, weights):
        clip = window(t, table, data["before"], data["after"], data["reset"],
                      None, data["actions"], signals)
        check_prediction(codec, net, weights, clip, data["squares"][t-1], data["errors"][t-1])
        return torch.from_numpy(clip[None]).cuda()

    def gradient(t, weights, images):
        losses, grad = prior.gradient(codec, net, weights, images)
        R.exact(losses, data["errors"][t-1, :2], f"training losses at {t}")
        return grad

    # Unlike the training graph, these updates each take the verified rate as a Python float.
    keys = ("weights", "m", "v")
    values = tuple(torch.from_numpy(initial[k]).cuda() for k in keys)
    for t in range(1, PULSE+1):
        images = observe(t, values[0].cpu().numpy())
        grad = gradient(t, values[0], images)
        values = advance(*values, torch.from_numpy(grad).cuda(), rates[t-1])
        if t in (1, PULSE):
            saved = snapshot(1) if t == 1 else state(folder/"pulse.npz", END+PULSE)
            for k, x in zip(keys, values, strict=True):
                R.exact(x.cpu().numpy(), saved[k], f"Adam {k} at {t}")
            if t == 1:
                print(t, "float64 Adam maximum errors", R.adam(initial, saved, grad, BASE))
    changed = np.flatnonzero(rates[:PULSE] != np.float32(BASE))+1
    require(changed.size and changed[-1] < PULSE, "Need a return to the normal rate in the audit")
    print("Matched first", PULSE, "updates including changed rates at", changed.tolist(), flush=True)
    for t in sorted(set(TICKS) | set(OPTIMIZER)):
        if t < PULSE or t == END:
            continue
        w = (snapshot(t)["weights"] if t in OPTIMIZER else
             np.load(folder/f"weights/{t}.npy", allow_pickle=False))
        images = observe(t+1, w)
        if t == END-1:
            grad = gradient(END, torch.from_numpy(w).cuda(), images)
            delta = R.adam(snapshot(t), snapshot(END), grad, float(rates[-1]))
            print(END, "float64 Adam maximum errors", delta)
    V.check_base(codec, frozen)
    print("Verified sampled command predictions, outcomes and losses with frozen vision.", flush=True)


def run(out, practice, gpu, vision, dip=False):
    files = R.manifest(practice, PRACTICE)
    R.verified(practice, files, "practice/optimizer/100000.npz")
    initial = V.optimizer(practice/"practice", END)
    parent = R.verified(practice, files, "practice/weights/100000.npy")
    R.exact(initial["weights"], np.load(parent, allow_pickle=False), "initial practice weights")
    folder = out/"arms"/"Explorer"
    with np.load(folder/"stream.npz", allow_pickle=False) as live:
        data = dict(live)
    hits = schedule(data, dip)
    print("Hits", int(hits.sum()), "reduced decisions" if dip else "boosted decisions",
          int((data["rates"] != np.float32(BASE)).sum()),
          "mean learning rate", data["rates"].mean(dtype=np.float64), flush=True)
    signals = lights(END)
    if gpu:
        replay(folder, initial, data, signals, vision)
    else:
        verify(folder, practice, files, initial, data, signals, dip)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--dip", action="store_true", help="Audit vm-00428's reduced rate")
    for flag in ("out", "practice", "vision"):
        parser.add_argument("--"+flag, type=Path, required=flag != "vision")
    args = parser.parse_args()
    if args.gpu and args.vision is None:
        parser.error("--gpu requires --vision")
    run(**vars(args))
