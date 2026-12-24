"""Task 00435. Measure unassisted behavior under vm-00419's Standard protocol."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from command_train import checked
import cursor_eval as play
from cursor_train import digest
from cursorloop_train import ARMS, SOURCE, TICKS, END, START
from priming_audit import require
from ratecontrol import manifest
from salience import WIDTH
from square_eval import feedback, rollout
from stream_live import save


def baseline(parent, files, tick, data):
    source = checked(parent, files, f"Lit/Standard/forecasts/{tick}.npz")
    with np.load(source, allow_pickle=False) as reference:
        require(set(data) == set(reference.files), "Different test fields")
        for key, value in data.items():
            np.testing.assert_array_equal(value, reference[key], strict=True, err_msg=key)


@torch.inference_mode()
def evaluate(out, parent, vision, follow):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Wrong test card")
    files = manifest(parent, SOURCE)
    codec, net = play.initial(vision, "cuda")
    require(not any(m.training or any(p.requires_grad for p in m.parameters())
                    for m in (codec, net)), "Unfrozen assessment")
    starts = play.trials()
    lights = feedback(len(starts))
    for name in ARMS:
        folder = out/"arms"/name
        path = folder/"info.json"
        deadline = time.monotonic()+1800
        while follow and not path.exists() and time.monotonic() < deadline:
            time.sleep(2)
        info = json.loads(path.read_text())
        ticks = TICKS if name == "Normal" else (END,)
        require(info["arm"] == name and info["ticks"] == list(ticks) and
                info["parent"] == SOURCE and info["number"] == 420, "Unexpected continuation")
        (folder/"forecasts").mkdir(exist_ok=True)
        for t in ticks:
            vector = np.load(folder/"weights"/f"{t}.npy", allow_pickle=False)
            require(vector.dtype == np.float32 and vector.shape == (WIDTH,) and
                    np.isfinite(vector).all(), "Invalid weights")
            if t == END:
                require(digest(vector) == info["sha256"], "Wrong final weights")
            torch.nn.utils.vector_to_parameters(torch.from_numpy(vector).cuda(), net.parameters())
            data = rollout(starts, lambda x: play.predict(codec, net, x, "cuda"), lights)
            if t == START or name in ("Frozen", "Stuck", "Escape"):
                baseline(parent, files, 100000 if name in ("Stuck", "Escape") else START, data)
            require(digest(torch.nn.utils.parameters_to_vector(net.parameters()).cpu().numpy())
                    == digest(vector), "Test modified parameters")
            save(folder/"forecasts"/f"{t}.npz", data)
            row = play.scores(data)["held"]
            print(name, t, "unassisted first and both", row["hit"], row["second"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--follow", action="store_true")
    evaluate(**vars(parser.parse_args()))
