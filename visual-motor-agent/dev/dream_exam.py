"""Task 00277. Evaluate saved predictors in a separate process from training.

Run once after 24k D ticks and again with --extend only if confirm.flag exists.
The empty flag is the only evaluation signal needed to resume training. The
final summary always includes the initial trial and compares it with vm-00261.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from folio_eval import archive
import joint_scores as S
import joint_train as J
import recovery_eval as E
import shift_train as T


def weights(folder, baseline, tick):
    """Require identical D exposure and optimizer clocks at corresponding times."""
    state = T.checkpoint(folder, tick, "Pixels")
    expected = 900480 + J.steps(tick, 4)
    # vm-00262 hashes the concatenation of the per-episode digests. The
    # vm-00261 checkpoints instead hashed the raw stream, so use its trace.
    with np.load(baseline/"Run"/"training.npz", allow_pickle=False) as data:
        hashes = data["sha256"][:tick//500]
    if (hashes.shape != (tick//500, 32) or hashes.dtype != np.uint8
            or state["updates"] != expected or state["input_sha256"] != hashlib.sha256(hashes).hexdigest()):
        raise ValueError(f"Different D input stream or optimizer step at {tick}")
    if tick == 0:
        previous = T.checkpoint(baseline/"Run", tick, "Pixels")
        if previous["updates"] != expected:
            raise ValueError("Wrong vm-00261 fork clock")
    for key in ("weights", "moments"):
        if state[key].dtype != torch.float32:
            raise ValueError(f"Expected float32 {key} at {tick}")
        if tick == 0:
            torch.testing.assert_close(state[key], previous[key], rtol=0, atol=0)
    return state["weights"]


@torch.inference_mode()
def record(folder, vision, baseline, times, device="cuda"):
    """Use the same frozen codec, history batches and image selection as vm-00261."""
    codec, predictor = T.initial(vision, device)
    codes = J.histories(codec)
    for t in times:
        w = weights(folder, baseline, t)
        images = J.forecast(codec, predictor, w.to(device), codes)
        if t == 0:
            E.record(baseline/"Run"/"0.npz", images, True)
        E.record(folder/f"{t}.npz", images, False)


def reference(baseline, times):
    previous = json.loads((baseline/"summary.json").read_text())["rows"]
    result = {}
    for t in times:
        row = previous[str(t)]
        pct = S.percentages(row["pairs"], row["Discs"]["food"])
        if pct != row["pct"]:
            raise ValueError(f"Inconsistent vm-00261 counts at {t}")
        result[str(t)] = pct
    return result


def evaluate(out, vision, baseline, extend=False):
    folder = out/"Run"
    flag = out/"confirm.flag"
    times = (*S.SAVES, S.CONFIRM) if extend else S.SAVES
    saves = json.loads((folder/"info.json").read_text())["saves"]
    if tuple(saves) != times or any(type(t) is not int for t in saves):
        raise ValueError("Unexpected checkpoints for this evaluation phase")
    if extend and not flag.is_file():
        raise ValueError("Missing confirmation flag")
    controls = reference(baseline, times)
    targets = S.C.targets()
    rows = {}

    def read(t):
        row = S.score(folder/f"{t}.npz", targets)
        if t == 0 and row["pct"] != controls["0"]:
            raise ValueError("Different results at the starting predictor")
        rows[str(t)] = row
        print(t, row["pct"], "pass", S.passes(row), flush=True)

    if not extend:
        record(folder, vision, baseline, S.SAVES)
    for t in S.SAVES:
        read(t)
    eligible = S.continue_trial(rows)
    if not eligible and flag.exists():
        raise ValueError("Confirmation flag conflicts with the first six readings")
    if eligible and not extend:
        if (out/"summary.json").exists():
            raise ValueError("Cannot request confirmation after a final summary")
        if not flag.is_file():
            flag.touch(exist_ok=False)
        print("Continue through 48k", flush=True)
        return None
    if extend:
        record(folder, vision, baseline, (S.CONFIRM,))
        read(S.CONFIRM)
    first = next((t for t in S.SAVES[1:] if S.passes(rows[str(t)])), None)
    confirmed = extend and S.passes(rows[str(S.SAVES[-1])]) and S.passes(rows[str(S.CONFIRM)])
    report = dict(rows=rows, baseline=controls, first_pass=first, confirmed=confirmed)
    archive(out/"summary.json", report, False)
    print("First pass", first, "confirmed", confirmed, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "vision", "baseline"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--extend", action="store_true")
    torch.use_deterministic_algorithms(True)
    evaluate(**vars(parser.parse_args()))
