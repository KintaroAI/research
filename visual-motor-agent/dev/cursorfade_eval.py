"""Task 00436. Disable fading familiarity and assess both predictors on the original tests."""
import argparse
from pathlib import Path

import numpy as np
import torch

import cursor_eval as play
from cursor_train import digest
from cursorfade_train import ORDER, SOURCE, LOOPS, TICKS, PROBE, START, FROZEN
from cursorloop_eval import baseline
from deepgrowth_eval import vector
from command_train import checked
from priming_audit import require
from ratecontrol import manifest
from salience import WIDTH
from square_eval import feedback, rollout
from stream_live import save


@torch.inference_mode()
def evaluate(out, parent, loops, vision, follow):
    torch.use_deterministic_algorithms(True)
    require("3090" in torch.cuda.get_device_name(), "Expected original test device")
    files, prior = manifest(parent, SOURCE), manifest(loops, LOOPS)
    codec, net = play.initial(vision, "cuda")
    require(not any(m.training or any(p.requires_grad for p in m.parameters())
                    for m in (codec, net)), "Expected frozen assessment")
    starts = play.trials()
    light = feedback(len(starts))
    for name in ORDER:
        folder = out/"arms"/name
        for t in ((PROBE,) if name in FROZEN else TICKS):
            w = vector(folder, t, WIDTH, follow)
            torch.nn.utils.vector_to_parameters(torch.from_numpy(w).cuda(), net.parameters())
            data = rollout(starts, lambda x: play.predict(codec, net, x, "cuda"), light)
            require(digest(torch.nn.utils.parameters_to_vector(net.parameters()).cpu().numpy())
                    == digest(w), "Changed test parameters")
            if t == START or name in FROZEN:
                baseline(parent, files, START if t == START else 100000, data)
            if t == PROBE and name in ("Slow", "Stuck"):
                previous = checked(loops, prior, f"arms/{name}/forecasts/{t}.npz")
                with np.load(previous, allow_pickle=False) as ref:
                    require(set(data) == set(ref.files), "Different vm420 trial fields")
                    for k in data:
                        np.testing.assert_array_equal(data[k], ref[k], strict=True)
            (folder/"forecasts").mkdir(exist_ok=True)
            save(folder/"forecasts"/f"{t}.npz", data)
            row = play.scores(data)["held"]
            print(name, t, "unassisted first and both", row["hit"], row["second"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "loops", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--follow", action="store_true")
    evaluate(**vars(parser.parse_args()))
