"""Task 00420. Expand the vm-00404 random update budget, keeping its draws and stream."""
import argparse
import json
from pathlib import Path

import torch

from priming_audit import require
import ratecontrol as base
from ratecontrol_check import verified
import ratecontrol_eval

CONTROL = "9ff5349f9ae8cdf437982ec61828e955ca2e9e99268b5423a6ced2c5407c0765"
ARM = "Thirty"
ARMS = ("Random", ARM, "Dense")
K = 809760


def check_control(control):
    files = base.manifest(control, CONTROL)
    info = json.loads(verified(control, files, "Random/info.json").read_text())
    expected = dict(arm="Random", seed=base.SEED, initial=base.INITIAL[0], lr=base.RATES["Random"],
                    k=base.K, width=base.WIDTH, frames_sha256=base.FRAMES, steps=list(base.SAVES),
                    base_sha256=base.shared_vision.SHA256, pilot=base.PILOT, million=base.MILLION)
    require(3*base.K == K and 10*K == 3*base.WIDTH and info["lr"] == 3e-5 and
            all(info[key] == value for key, value in expected.items()), "Mismatched 10% control")
    return info


def train(control, **kwargs):
    info = check_control(control)
    require(info["device"] == torch.cuda.get_device_name() and "3090" in info["device"]
            and info["torch"] == str(torch.__version__) and info["cuda"] == torch.version.cuda,
            "Expected the original random generator environment")
    with torch.cuda.stream(torch.cuda.Stream()):
        base.run(arm="Random", name=ARM, random_k=K, **kwargs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("train", "eval"):
        cmd = modes.add_parser(name)
        for option in ("out", "vision"):
            cmd.add_argument("--"+option, type=Path, required=True)
        if name == "train":
            for option in ("discs", "million", "pilot", "control"):
                cmd.add_argument("--"+option, type=Path, required=True)
        else:
            cmd.add_argument("--follow", action="store_true")
    options = vars(parser.parse_args())
    torch.use_deterministic_algorithms(True)
    if options.pop("mode") == "train":
        train(**options)
    else:
        ratecontrol_eval.evaluate(arms=(ARM,), **options)
