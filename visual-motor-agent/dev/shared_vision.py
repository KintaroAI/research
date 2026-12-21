"""Frozen visual interface for new Breakout, Discs and printed-text experiments.

Existing predictors must keep the encoder and decoder they trained against.
"""
import hashlib
from pathlib import Path

import torch

import duration_train


FOLDER = Path.home() / "data/research/visual-motor-agent/exp_00222"
TICK = 80000
SHA256 = "f2daeaf6502072e7821cc9bad0bcd6df35c08f587c4a5e7d5bf277eab1ad26ac"


def load(device="cpu", *, folder=FOLDER):
    """Load a verified pair without changing the next predictor's random initialization."""
    folder = Path(folder)
    path = folder / f"vision_{TICK}.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"Expected the vm-00222 80k visual checkpoint at {path}")
    # The visual model constructor seeds PyTorch, including visible CUDA devices.
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        return duration_train.load(folder, TICK, device)
