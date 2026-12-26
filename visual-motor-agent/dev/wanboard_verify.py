"""Task 00461. Rebuild the factual clips and audit the two reconstructions on CPU."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from boardvision_verify import cells
from cursor_check import array, require
import eight_verify as live
from manyblocks_verify import classify
import movingboard_verify as moving
from ratecontrol_check import exact
from twopass_eval import load_checkpoint


PROBES = "f35c476e8da2ec0fd1321534978b149285380f7473539ea419e78ac1fbe657b2"
SAMPLES = "e9baf3e5491edd25591ad651006c881d8d30c0fca69876c76d06a1048dc060b7"
FRAMES = {0: "bd825eaf9a60c98d95d211b9154c313bde9b32d2d2c3d55dabe5fdc5cb878706",
          25: "90d9cf653ca5e4b5a64b8bbabbf7a499665c6fa6fb8e1f3256440370b0263796"}


def check_file(path, expected):
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == expected, "Changed archive "+path.name)


def load(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def warm(probes):
    """Render all 32 demonstrated outcomes from states, including the step across the join."""
    poses = np.concatenate([probes["previous"], probes["future"]], axis=1)
    actions = np.concatenate([probes["prior_actions"], probes["teacher"]], axis=1)
    lights = np.concatenate([probes["prior_lights"], probes["target_lights"]], axis=1)
    images = live.practice(poses, actions, lights)
    exact(images[:, -8:], probes["target"], "vm445 true futures")
    return dict(anchor=live.feedback(poses[:, 0]), actions=actions, source=images, target=images)


def short(probes, sigma):
    """Render the hidden pre-action pose separately from the four visible frames."""
    dark = np.full((len(probes["starts"]), 1), -1, np.int8)
    # The renderer skips its first pose. Repeat the predecessor so it becomes the output.
    initial = np.repeat(probes["starts"][:, :1], 2, axis=1)
    anchor = moving.render(initial, dark, None)[:, 0]
    return dict(anchor=anchor, actions=probes["actions"], source=probes[f"Speckled_{sigma}"],
                target=probes["Speckled_0"])


def check_inputs(data, expected):
    for key, original in expected.items():
        exact(data[key], original, key)
    target = expected["target"]
    require((live.read(data["anchor"]) == 48*64).all(), "Anchor contains a command")
    require(np.all(data["actions"] == live.read(target).argmax(-1)), "Misaligned commands")
    require(np.all(live.read(target).max(-1) == 48*225+16*48), "Bad command texture")
    for model in ("Wan", "Moving"):
        array(data[model], target.shape, np.uint8, model)


def readout(images, target, actions):
    """Independent template gain and integer brightness checks, one frame at a time."""
    reference = classify(cells(target))
    require((reference < 5).all(), "Tied cell in the real board")
    decoded = classify(cells(images))
    unique = (decoded != 5).all(-1)
    # Codes 1 and 2 are the cursor and ring bits. A cell marked 3 holds both.
    objects = {name: unique & ((decoded & bit) == (reference & bit)).all(-1)
               for name, bit in (("cursor", 1), ("ring", 2), ("blocks", 4))}
    board = objects["cursor"] & objects["ring"] & objects["blocks"]
    totals = live.read(images)
    correct = np.take_along_axis(totals, actions[..., None], axis=2)
    winner = (totals >= correct).sum(-1) == 1
    # Midway between 48 and 180.75 gray levels, inclusive.
    command = winner & (correct[..., 0] >= 7320)
    difference = np.abs(images.astype(np.int16)-target).sum((-1, -2))
    return dict(board=board, winner=winner, command=command, joint=command & board, error=difference, **objects)


def counts(masks, actions):
    n, steps = actions.shape
    tail = min(steps, 8)
    refresh = (actions[:, -tail:] == 4).any(-1)

    def group(take, length):
        subset = {k: v[take, -length:] for k, v in masks.items()}
        error = subset.pop("error")
        total = int(take.sum())
        row = dict(clips=total, frames=total*length,
                   mae=int(error.sum())/(error.size*4096) if error.size else None)
        for key, values in subset.items():
            row[key] = int(values.sum())
        for name, key in (("all_board", "board"), ("all_commands", "command"), ("all_joint", "joint")):
            row[name] = int(subset[key].all(-1).sum())
        return row

    every = np.ones(n, bool)
    return dict(all=group(every, steps), tail=group(every, tail),
                refresh=group(refresh, tail), stable=group(~refresh, tail),
                by_step={k: m.sum(axis=0).tolist() for k, m in masks.items() if k != "error"})


def compare(expected, saved, label):
    for group, row in expected.items():
        record = saved[group]
        for key, number in row.items():
            check = record[key]
            if key == "mae" and number is not None:
                match = abs(check-number) < 1.e-6
            else:
                match = check == number
            require(match, f"{label} {group} {key} expected {number}, recorded {check}")


@torch.inference_mode()
def replay_moving(model, data):
    """Read one four-frame code at a time on evenly spaced examples, including both ends."""
    ids = np.linspace(0, len(data["target"])-1, 8, dtype=int)
    x = torch.from_numpy(data["source"][ids].reshape(-1, 4, 64, 64))
    frames = model.paint(model.codes(x))
    require(torch.isfinite(frames).all(), "Nonfinite Moving replay")
    expected = data["Moving"][ids]
    y = (frames*255).round().clamp(0, 255).byte().numpy().reshape(expected.shape)
    return live.close_pixels(y, expected, "Moving reconstruction")


def check_timing(metadata):
    """Check visible frame counts and the separate Wan anchor in the recorded dimensions."""
    require(metadata["batch"] == 8 and metadata["precision"] == "float32", "Unexpected benchmark")
    delta = metadata["prefix_max_abs"]
    require(np.isfinite(delta) and delta >= 0, "Invalid recorded prefix error")
    for name, n, groups in (("Warm", 180, 8), ("Clean", 792, 1), ("Noisy", 792, 1)):
        timing = metadata["timing_ms"][name]
        for model, shape in (("Moving", [groups, 64, 4, 4]), ("Wan", [16, groups+1, 8, 8])):
            row = timing[model]
            require(row["codes"] == shape, "Incorrect latent dimensions")
            require(row["samples"] == n//8 and np.isfinite(row["median"]) and row["median"] > 0,
                    "Invalid full-batch timing")


def verify(out, stream, vision):
    check_file(stream/"eval/probes.npz", PROBES)
    check_file(vision/"samples.npz", SAMPLES)
    check_file(vision/"Moving/vision_40000.pt", live.VISION)
    model = load_checkpoint(vision/"Moving", "Moving", 40000, "cpu")
    metadata = json.loads((out/"run.json").read_text())
    check_timing(metadata)
    # Wan count from the 194 floating-point tensors in the pinned safetensors header.
    expected_params = dict(Moving=sum(p.numel() for p in model.parameters()), Wan=126892531)
    require(metadata["moving"] == live.VISION and metadata["params"] == expected_params,
            "Incorrect model metadata")
    probes = load(stream/"eval/probes.npz")
    tests = moving.samples(vision)
    saved = json.loads((out/"summary.json").read_text())
    for label, sigma in (("Warm", None), ("Clean", 0), ("Noisy", 25)):
        data = load(out/(label+".npz"))
        if sigma is None:
            expected = warm(probes)
            earlier = probes["ceiling"]
        else:
            expected = short(tests, sigma)
            old = vision/f"Moving/frames/Speckled_{sigma}_1.npz"
            check_file(old, FRAMES[sigma])
            earlier = load(old)["frames"]
        check_inputs(data, expected)
        reference = data["Moving"][:, -earlier.shape[1]:]
        archive_error = live.close_pixels(earlier, reference, label)
        cpu_error = replay_moving(model, data)
        print(label, "inputs matched. Moving maximum gray difference vs archive and CPU",
              archive_error, cpu_error)
        for name in ("Moving", "Wan"):
            masks = readout(data[name], data["target"], data["actions"])
            rows = counts(masks, data["actions"])
            compare(rows, saved[label][name], label+" "+name)
            print(label, name, "verified all groups. Joint tail clips", rows["tail"]["all_joint"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "stream", "vision"):
        parser.add_argument("--"+key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
