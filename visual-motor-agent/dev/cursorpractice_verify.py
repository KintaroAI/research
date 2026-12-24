"""Task 00438. Replay both lives and sample forecasts from the learned practice state."""
import argparse
from pathlib import Path

import numpy as np
import torch

from cursorblock_verify import PARENT, R, V, digest, read_json, require, verify_arms
from cursorblock_audit import END, Table, lights, replay


def run(out, parent, gpu, vision):
    R.manifest(parent, PARENT)
    folder = out/"practice"
    info = read_json(folder/"info.json")
    require(info["number"] == 423 and info["parent"] == PARENT and info["updates"] == END
            and info["vision"] == V.shared_vision.SHA256, "Unexpected source")
    initial = V.optimizer(folder, END)
    R.exact(initial["weights"], np.load(folder/"weights/100000.npy", allow_pickle=False),
            "Practice optimizer and predictor")
    if not gpu:
        source = digest((folder/"optimizer/100000.npz").read_bytes())
        verify_arms(out, initial, number=423, parent_hash=source)
        return
    torch.use_deterministic_algorithms(True)
    require("4090" in torch.cuda.get_device_name(), "Use the original training card")
    table, signals = Table(), lights(END)
    codec, net = V.initial(vision, "cuda")
    net.requires_grad_(True)
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    for name in ("Ordinary", "Explorer"):
        replay(out/"arms"/name, codec, net, table, signals, initial)
    V.check_base(codec, frozen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    for flag in ("out", "parent", "vision"):
        parser.add_argument("--"+flag, type=Path, required=flag != "vision")
    run(**vars(parser.parse_args()))
