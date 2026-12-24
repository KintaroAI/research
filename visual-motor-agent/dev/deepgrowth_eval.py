"""Task 00429. Replay frozen control on the same boards and light patterns as vm-00411."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from command_eval import wait
from command_train import checked
import cursor_eval as play
from cursor_train import digest
from deepgrowth import extend, TICKS, EXTRA, WIDTH
from folio_eval import archive
from movecheck import SOURCE
from priming_audit import require
from ratecontrol import manifest
from square_eval import feedback, rollout
from stream_live import save


def vector(folder, tick, width, follow=False):
    if follow:
        wait(folder, tick)
    state = json.loads((folder/f"state_{tick}.json").read_text())
    w = np.load(folder/"weights"/f"{tick}.npy", allow_pickle=False)
    require(w.shape == (width,) and w.dtype == np.float32 and np.isfinite(w).all()
            and state == dict(tick=tick, sha256=digest(w)), "Invalid growth snapshot")
    return w


@torch.inference_mode()
def run(out, vision, parent, follow):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Use the original evaluation card")
    files = manifest(parent, SOURCE)
    starts = play.trials()
    light = feedback(len(starts))
    codec, net = play.initial(vision, "cuda")
    for arm, ticks, width in (("Base", EXTRA, WIDTH), ("Grown", TICKS, 2*WIDTH)):
        if arm == "Grown":
            extend(net, "cuda").eval().requires_grad_(False)
        require(not net.training and not codec.training and not any(
            p.requires_grad for m in (codec, net) for p in m.parameters()), "Expected frozen model")
        folder = out/arm
        (folder/"forecasts").mkdir(exist_ok=True)
        for t in ticks:
            w = vector(folder, t, width, follow)
            torch.nn.utils.vector_to_parameters(torch.from_numpy(w).cuda(), net.parameters())
            data = rollout(starts, lambda x: play.predict(codec, net, x, "cuda"), light)
            if t == 0:
                path = checked(parent, files, "Ordinary/forecasts/100000.npz")
                with np.load(path, allow_pickle=False) as source:
                    require(set(data) == set(source), "Different forecast fields")
                    for k in data:
                        np.testing.assert_array_equal(data[k], source[k], strict=True)
                print("Exact pre-training equality across every recorded field", flush=True)
            require(digest(torch.nn.utils.parameters_to_vector(net.parameters()).cpu().numpy())
                    == digest(w), "Model changed during control")
            save(folder/"forecasts"/f"{t}.npz", data)
            row = dict(tick=t, sha256=digest(w), **play.scores(data))
            archive(folder/f"test_{t}.json", row, False)
            print(arm, t, "hit and second", row["held"]["hit"], row["held"]["second"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow", action="store_true")
    for name in ("out", "parent", "vision"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
