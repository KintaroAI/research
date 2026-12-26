"""Task 00462. Replay both ends of continued training and all frozen decisions from the tag."""
import argparse
from pathlib import Path

import numpy as np
import torch

import eight_verify
import eightlong_play as live
import eightlong_train as train
from priming_audit import require


def chunk(data, begin, end):
    """Read the 31 already visible outcomes and one subsequent frame per update."""
    require(begin >= 31 and end > begin, "An uninterrupted past is required")
    s = slice(begin-31, end)
    return eight_verify.feedback(data["after"][s], data["actions"][s], data["lights"][s])


def replay_updates(folder, vision, state, data, at, end):
    """Independent renderer and contiguous slices; no random game or lamp generator here."""
    model = train.restore(vision, state, at)
    pixels = torch.from_numpy(chunk(data, at, end)).cuda()
    values = torch.empty((end-at, 2), device="cuda")
    for j in range(end-at):
        values[j].copy_(model.step(pixels[None, j:j+32])[:2])
    actual = train.state_at(model, end)
    expected = np.load(folder/"losses.npy", allow_pickle=False)[at-train.START:end-train.START]
    np.testing.assert_array_equal(values.cpu().numpy(), expected, strict=True)
    with np.load(folder/f"optimizer/{end}.npz", allow_pickle=False) as saved:
        for key, value in actual.items():
            np.testing.assert_array_equal(value, saved[key], strict=True, err_msg=f"{end} {key}")
    print("Matched loss pairs, predictor weights, moments and clock for", at+1, "to", end, flush=True)


def check_play(out, vision, control=None):
    model, weights = live.load(out, vision, control)
    data, frames, audit, hashes = live.rollout(model, weights)
    folder = (out if control is None else out/"control")/"play"
    for name, arrays in (("stream", data), ("audit", audit)):
        with np.load(folder/f"{name}.npz", allow_pickle=False) as saved:
            require(set(arrays) == set(saved.files), "Changed replay fields")
            for key, value in arrays.items():
                np.testing.assert_array_equal(saved[key], value, strict=True, err_msg=key)
    forecasts = np.load(folder/"forecasts.npy", mmap_mode="r", allow_pickle=False)
    require(frames.shape == forecasts.shape and frames.dtype == forecasts.dtype, "Forecast format changed")
    for i in range(0, len(frames), 512):
        np.testing.assert_array_equal(forecasts[i:i+512], frames[i:i+512], strict=True)
    require(len(set(hashes.values())) == 1, "Frozen predictor changed")
    print("Matched all", len(frames), "frozen actions, real outcomes and", len(frames)*8, "forecast frames")


def replay(out, parent, vision):
    state, _ = train.source(parent)
    folder = out/"demo"
    with np.load(folder/"stream.npz", allow_pickle=False) as stream:
        data = {key: stream[key] for key in ("after", "actions", "lights")}
    replay_updates(folder, vision, state, data, train.START, train.START+500)
    with np.load(folder/f"optimizer/{train.STOP-500}.npz", allow_pickle=False) as last:
        replay_updates(folder, vision, dict(last), data, train.STOP-500, train.STOP)
    check_play(out, vision, parent)
    check_play(out, vision)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "parent", "vision"):
        ap.add_argument("--"+key, required=True, type=Path)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        replay(**vars(ap.parse_args()))
