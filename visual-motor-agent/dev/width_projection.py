"""Task 00236. Project measured displacements to see what an error costs at +16."""

import argparse
import json
from pathlib import Path

import numpy as np
import printed_objects as O
from printed_check import reconstruct
from printed_train import load
from width_motion import assignment, displacement, summary, wrap


def project(exam, model):
    e, s = exam.regular()
    clips = exam.frames[e[:, None], s[:, None] + np.arange(-3, 1)]
    decoded = reconstruct(model, clips.reshape(-1, 64, 64), 0).reshape(clips.shape)
    tracks = dict(original=displacement(clips), reconstructed=displacement(decoded))
    pos = exam.state["pos"]
    first, future = pos[e, s - 3, :2], pos[e, s + 16, :2]
    # Each of 19 consecutive increments must agree with the first, including
    # the three observed increments. Use this flag only to group scored errors.
    path = pos[e[:, None], s[:, None] + np.arange(-3, 17), :2]
    increments = wrap(np.diff(path, axis=1))
    straight = np.isclose(increments, increments[:, :1], atol=1e-8, rtol=0).all((1, 3))
    scores = {}
    for label, (start, delta) in tracks.items():
        projected = start + (19 / 3) * delta
        swap = assignment(first, start)
        projected[swap] = projected[swap, ::-1]
        scores[label] = np.linalg.norm(wrap(projected - future), axis=-1)
    return straight, scores


def main(vision, shared, out):
    model = load(vision, 40000, "cpu")
    rows = [project(O.recording(shared, "discs", k), model) for k in O.E.EXAMS]
    straight = np.concatenate([s for s, _ in rows])
    masks = dict(all=np.ones_like(straight), straight=straight, other=~straight)
    result = {}
    for label in ("original", "reconstructed"):
        error = np.concatenate([r[label] for _, r in rows])
        result[label] = {k: summary(error[mask]) for k, mask in masks.items()}
    print(result)
    (out / "projection.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("vision", "shared", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    main(**vars(parser.parse_args()))
