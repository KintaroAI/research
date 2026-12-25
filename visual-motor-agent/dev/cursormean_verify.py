"""Task 00445. Check the constant penalty against the original Reward trajectory."""
import argparse
import copy
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from cursorblock_audit import Table
from cursorblock_verify import END, R, TICKS, V, lights, prior, read_json, require
from cursorboost_verify import PRACTICE
from cursormean_train import TEACHERS
from cursorteach_control_verify import paired
from cursorteach_verify import MIX, RATE, replay, same_prefix, schedule, teacher, verify

# The intended decimal coefficient and the float32 value used by the optimizer
# have different precisions. Check the former in rational arithmetic.
MEAN = Fraction(571546, 1000000)


def settings(info, arm, parent):
    require(arm in ("Mean", "Slow", "Reward"), "Unknown student")
    new = arm == "Mean"
    device = info.get("device", "")
    expected = dict(number=430 if new else 429, arm=arm, parent=parent, vision=V.shared_vision.SHA256,
                    device=device, ticks=list(TICKS), updates=END, clock=2*END, seed=43701,
                    light_seed=43702, lr=RATE, alpha=.18, half_life=4, teacher_rate=MIX,
                    penalty=float(MEAN) if new else 1., length=0 if new else 4,
                    hit_penalty=float(MEAN) if new else .1 if arm == "Reward" else 1.)
    require("3090" in device and info == expected, "Wrong settings for "+arm)


def constant(data):
    R.exact(data["penalty"], np.full(END, float(MEAN), np.float32), "Mean penalty")
    gap = prior.array(data["teacher_loss"], (END, 2), np.float32, "teacher losses")
    require(gap.min() >= 0 and gap[:, 1].max() <= 1, "Invalid teacher disagreement")


def average(reward):
    """Recover the union of successful click windows and its nominal mean."""
    schedule("Reward", reward)
    n = len(reward["penalty"])
    discounted = int((reward["penalty"] < 1).sum())
    return Fraction(10*n-9*discounted, 10*n)


def references(teachers, parent, weights, data):
    files = R.manifest(teachers, TEACHERS)
    for name in ("Reward", "Slow"):
        def source(path):
            return R.verified(teachers, files, f"arms/{name}/{path}")

        settings(read_json(source("info.json")), name, parent)
        for kind in ("weights", "teacher"):
            R.exact(np.load(source(kind+"/0.npy"), allow_pickle=False), weights, name+" "+kind)
        with np.load(source("stream.npz"), allow_pickle=False) as saved:
            other = dict(saved)
        if name == "Reward":
            require(average(other) == MEAN, "Different mean from archived Reward")
            print("Reward mean", float(MEAN), "from", int((other["penalty"] < 1).sum()),
                  "discounted updates.", flush=True)
        else:
            schedule("Slow", other)
        # The first forward passes are common. Different penalty coefficients
        # can already change the first Adam update on this device.
        same_prefix(data, {k: v for k, v in other.items() if k != "penalty"}, 1)
        shared = paired(data, other, frozen=True)
        print("Shared actions with", name, "before divergence", shared, flush=True)
        del other


def run(out, practice, teachers, gpu, vision):
    files = R.manifest(practice, PRACTICE)
    key = "practice/optimizer/100000.npz"
    R.verified(practice, files, key)
    initial = V.optimizer(practice/"practice", END)
    path = R.verified(practice, files, "practice/weights/100000.npy")
    R.exact(np.load(path, allow_pickle=False), initial["weights"], "initial practice weights")
    folder = out/"arms/Mean"
    settings(read_json(folder/"info.json"), "Mean", files[key])
    R.exact(np.load(folder/"weights/0.npy", allow_pickle=False), initial["weights"], "Mean student")
    R.exact(teacher(folder, 0), initial["weights"], "Mean teacher")
    with np.load(folder/"stream.npz", allow_pickle=False) as saved:
        data = dict(saved)
    constant(data)
    signals = lights(END)
    if gpu:
        torch.use_deterministic_algorithms(True)
        require("3090" in torch.cuda.get_device_name(), "Use the original training card")
        codec, net = V.initial(vision, "cuda")
        teacher_net = copy.deepcopy(net).requires_grad_(False)
        net.requires_grad_(True)
        frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
        replay(folder, codec, net, teacher_net, initial, data, signals, Table())
        V.check_base(codec, frozen)
    else:
        references(teachers, files[key], initial["weights"], data)
        verify(folder, initial, data, signals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    for flag in ("out", "practice", "teachers", "vision"):
        parser.add_argument("--"+flag, type=Path, required=flag != "vision")
    args = parser.parse_args()
    if args.gpu and args.vision is None:
        parser.error("--gpu requires --vision")
    run(**vars(args))
