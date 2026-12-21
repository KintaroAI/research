"""Task 00236 follow-up. Measure food motion in the last four *observed* frames.

The tracker receives pixels only. It expects two solid discs, a 64x64 torus
and the typical food radius. Simulation positions enter only in scoring.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import printed_objects as O
from printed_check import reconstruct
from printed_train import load


def wrap(x):
    return (x + 32) % 64 - 32


def detect(pixels):
    """Two disc-sized peaks, refined by local centroids. Coordinates in (x, y)."""
    if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[1:] != (64, 64):
        raise ValueError("Expected 64 by 64 byte images")
    y, x = np.indices((64, 64))
    kernel = wrap(x) ** 2 + wrap(y) ** 2 <= 9.5**2
    mask = pixels > (21 + 94) / 2
    # Counts are integers. Round before choosing among equal peaks.
    scores = np.fft.irfft2(np.fft.rfft2(mask) * np.fft.rfft2(kernel), s=(64, 64)).round()
    points = []
    for i in range(2):
        row, col = np.unravel_index(scores.reshape(len(mask), -1).argmax(1), x.shape)
        center = np.stack([col, row], -1).astype(float) + 0.5
        for _ in range(2):
            dx = wrap(x + 0.5 - center[:, 0, None, None])
            dy = wrap(y + 0.5 - center[:, 1, None, None])
            weights = mask & (dx * dx + dy * dy <= 11**2)
            area = weights.sum((1, 2)).clip(min=1)
            center += np.stack([(a * weights).sum((1, 2)) / area for a in (dx, dy)], axis=1)
        points.append(center % 64)
        if i == 0:
            dx = wrap(x + 0.5 - center[:, 0, None, None])
            dy = wrap(y + 0.5 - center[:, 1, None, None])
            scores[dx * dx + dy * dy < 14**2] = -1
    return np.stack(points, axis=1)


def assignment(a, b):
    """Minimum total squared distance for two unordered centers."""

    def cost(v):
        return np.square(wrap(v - a)).sum((1, 2))

    return cost(b[:, ::-1]) < cost(b)


def displacement(clips):
    if not len(clips) or clips.shape[1:] != (4, 64, 64):
        raise ValueError("Expected one or more complete four-frame clips")

    def centers(t):
        return np.concatenate([detect(clips[i:i+64, t]) for i in range(0, len(clips), 64)])

    first, last = centers(0), centers(-1)
    swap = assignment(first, last)
    last[swap] = last[swap, ::-1]
    return first, wrap(last - first)


def errors(exam, model):
    e, s = exam.regular()
    clips = exam.frames[e[:, None], s[:, None] + np.arange(-3, 1)]
    decoded = reconstruct(model, clips.reshape(-1, 64, 64), 0).reshape(clips.shape)
    tracks = dict(original=displacement(clips), reconstructed=displacement(decoded))
    a, b = (exam.state["pos"][e, t, :2] for t in (s - 3, s))
    if list(exam.kinds[:2]) != [0, 0]:
        raise ValueError("Unexpected food ordering")
    delta = wrap(b - a)
    result = dict(stationary=np.linalg.norm(delta, axis=-1))
    for label, (start, observed) in tracks.items():
        # Identify each track once, by the true start only. No labels at the endpoint.
        swap = assignment(a, start)
        observed[swap] = observed[swap, ::-1]
        result[label] = np.linalg.norm(observed - delta, axis=-1)
    return result


def summary(error):
    return dict(
        n=error.size,
        within_one=int((error <= 1).sum()),
        within_two=int((error <= 2).sum()),
        median=float(np.median(error)),
        mean=float(error.mean()),
        p90=float(np.percentile(error, 90)),
    )


def main(vision, shared, out):
    model = load(vision, 40000, "cpu")
    runs = {str(seed): errors(O.recording(shared, "discs", name), model) for name, seed in O.E.EXAMS.items()}
    by_seed = {k: {label: summary(a) for label, a in row.items()} for k, row in runs.items()}
    total = {key: summary(np.concatenate([r[key] for r in runs.values()])) for key in next(iter(runs.values()))}
    print(total)
    (out / "motion.json").write_text(
        json.dumps(dict(total=total, runs=by_seed), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("vision", "shared", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    main(**vars(parser.parse_args()))
