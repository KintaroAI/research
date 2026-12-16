"""Common command line and evaluation adapter for deterministic clip models."""
import argparse
import json
from pathlib import Path

import torch

import latent_wm as L


def life_args(description, **extra):
    """Parse the latent model's life options and any experiment-specific arguments."""
    parser = argparse.ArgumentParser(description=description)
    train = parser.add_subparsers(required=True).add_parser("life")
    train.add_argument("--config", required=True)
    train.add_argument("--seed", type=int, default=1)
    train.add_argument("-o", "--out", required=True)
    train.add_argument("--steps", type=int, default=60000)
    train.add_argument("--save_every", type=int, default=5000)
    train.add_argument("--set", action="append", default=[], metavar="env.KEY=VALUE")
    for key, default in L.DEFAULT.items():
        if key != "size":
            train.add_argument("--" + key, type=type(default), default=default)
    for key, kwargs in extra.items():
        train.add_argument("--" + key, **kwargs)
    options = vars(parser.parse_args())
    env = {}
    for item in options.pop("set"):
        key, _, value = item.partition("=")
        if not key.startswith("env.") or len(key) == 4 or not value:
            parser.error("--set expects env.KEY=VALUE")
        env[key[4:]] = json.loads(value)
    if options["save_every"] < 1:
        parser.error("--save_every must be positive")
    return dict(options, env_set=env)


def load(model_type, path, device="cpu"):
    saved = torch.load(path, map_location=device, weights_only=True)
    model = model_type(saved["cfg"]).to(device)
    model.load_state_dict(saved["state"])
    return model.eval()


class Latent(L.Latent):
    """Set model_type in a subclass. A model with early exits supplies pass_count."""
    model_type = None

    def __init__(self, run, step=None, device=None, decode="mode", dice=0, passes=None):
        if decode != "mode":
            raise ValueError("This model uses deterministic decoding")
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        path = Path(run) / ("ckpt_final.pt" if step is None else f"ckpt_{step:08d}.pt")
        self.model = load(self.model_type, path, device)
        if hasattr(self.model, "pass_count"):
            self.npass = self.model.pass_count(passes)
        elif passes in (None, 1):
            self.npass = 1
        else:
            raise ValueError("This model uses a single pass")
        self.device, self.params = str(device), L.n_params(self.model)
        self.keep = self.model.cfg["window"] - self.model.block
        self.passes, self.unsettled = [], 0
        self.decode, self.gen = decode, None
