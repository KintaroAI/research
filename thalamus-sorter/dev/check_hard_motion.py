"""Independent ts-00035 audit. Use the ts-00034 checker's image routines.

Recover the intended and perturbed directions from the original velocity
vectors, recompute decisions in degrees, forecast separately per side and
count both label sets. No import of the experiment or forecasting code.
"""
import argparse
import base64
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from check_cue_motion import center, close, correlation, logistic, match, require, verify_pixels


def compare(x, y):
    if isinstance(y, dict):
        require(x.keys() == y.keys(), "Summary fields")
        for key in y:
            compare(x[key], y[key])
    elif isinstance(y, float):
        close(x, y)
    else:
        require(x == y, "Recount mismatch")


def duplicate(x):
    """Expand one scene to both possible window layouts."""
    return np.stack((x, x[:, ::-1]), axis=1).reshape((-1,) + x.shape[1:])


def bearing(v):
    return np.degrees(np.arctan2(v[..., 1], v[..., 0]))


def circular_distance(x, y):
    return np.abs((x - y + 180) % 360 - 180)


def verify_input(original, d, offsets):
    for field in ("gap", "patches", "angles", "target", "weights", "actual"):
        match(d[field], original[field])
    for key, ref in (("cue_motion", "cue_motion"), ("soft_gain", "Match_gain"),
                     ("soft", "Match_xy"), ("cues", "cues"), ("headings", "headings")):
        match(d[key][:, :3], original[ref])
    match(d["local_motion"], original["local_motion"])
    match(d["direct"], original["Direct_xy"])
    match(d["gap"], np.repeat([15, 30, 60, 120], 384))
    scene = original["scene_state"]
    a = verify_pixels(scene, d["patches"]).reshape(-1, 2)
    close(circular_distance(a, d["angles"]), 0)
    actual = duplicate(scene[:, :, :2] + scene[:, :, 2:4]) + np.array([[0, 0], [24, 0]])
    close(d["actual"], actual)
    require((np.linalg.norm(actual[:, 0] - actual[:, 1], axis=1) > 2).all(), "Hit regions overlap")
    # Derive intended motion from angles. Rotate original vectors, leaving the
    # current center and intensity untouched. Redraw both frames independently.
    base = original["cue_state"]
    c = bearing(base[:, :2, 2:4])
    left = circular_distance(c, a[:, :1]) < circular_distance(c, a[:, 1:])
    positions = [base]
    for step in offsets[1:]:
        state = base[:, :2].copy()
        change = np.deg2rad(np.where(left, step, -step))
        z = state[:, :, 2] + 1j * state[:, :, 3]
        z *= np.exp(1j * change)
        state[:, :, 2] = z.real
        state[:, :, 3] = z.imag
        positions.append(state)
    headings = []
    for group, state in enumerate(positions):
        start = 2 * group + 1 if group else 0
        pixels = d["cues"][:, start:start + state.shape[1]]
        match(pixels[:, :, 1], original["cues"][:, :state.shape[1], 1])
        headings.append(verify_pixels(state, pixels).reshape(len(state), -1))
    headings = np.concatenate(headings, axis=1)
    close(circular_distance(headings, d["headings"]), 0)
    distances = circular_distance(headings[:, :, None], a[:, None, :])
    close(distances[:, 2, 0], distances[:, 2, 1])
    scored = np.delete(distances, 2, axis=1)
    require((np.abs(scored[:, :, 0] - scored[:, :, 1]) > 1e-8).all(), "Ambiguous label")
    nearest = duplicate(scored.transpose(0, 2, 1)).argmin(1).reshape(len(actual), len(offsets), 2)
    match(d["visible"], nearest)
    match(d["target"], nearest[:, 0])
    print("Source, both scene layouts and all re-rendered cue pixels match.")
    return actual, nearest


def predict(d):
    w = d["weights"].T
    patch = d["patches"][:, :, :2].reshape(-1, 2, 24, 24)
    v = duplicate((correlation(patch) @ w).reshape(-1, 2, 2))
    p = duplicate(center(patch[:, 1]).reshape(-1, 2, 2))
    p[:, 1, 0] += 24
    directions = correlation(d["cues"].reshape(-1, 2, 24, 24)) @ w
    cues = np.repeat(directions.reshape(len(d["gap"]), -1, 2), 2, axis=0)
    close(v, d["local_motion"])
    close(cues, d["cue_motion"])
    require((np.linalg.norm(v, axis=2) > 0).all(), "Undefined local direction")
    require((np.linalg.norm(cues, axis=2) > 0).all(), "Undefined cue")
    # Use atan2 and circular subtraction instead of acos of a dot product.
    distances = circular_distance(bearing(v)[:, None, :], bearing(cues)[:, :, None])
    margin = np.abs(distances[:, :, 0] - distances[:, :, 1])
    close(margin, d["margin"])
    require((margin > 1e-9).all(), "Potential tie")
    match(d["tie"], margin == 0)
    keep = margin > 4.
    match(d["keep"], keep)
    soft = logistic(cues, v)
    winner = distances.argmin(2)
    match(d["hard_gain"], np.eye(2)[winner])
    close(d["soft_gain"], soft)
    # Mix independently calculated per-window forecasts only after prediction.
    local = p + v
    scene = np.arange(len(v))[:, None]
    outputs = dict(hard=local[scene, winner], reverse=local[scene, 1-winner],
                   direct=local[scene, d["target"]], soft=soft @ local)
    for label, value in outputs.items():
        close(d[label], value)
    print("Independently matched all decisions and forecasts from pixels.")
    return outputs, winner, keep, soft[:, 2, 0]


def recount(xy, actual, requested, visible, use):
    count = 0
    metrics = {label: dict(hits=0, paired=0) for label in ("intended", "visible")}
    for forecast, truth, want, closest, mask in zip(xy, actual, requested, visible, use, strict=True):
        count += int(mask[0]) + int(mask[1])
        for name, target in (("intended", want), ("visible", closest)):
            good = [mask[q] and math.dist(forecast[q], truth[target[q]]) <= 1. for q in range(2)]
            metrics[name]["hits"] += int(good[0]) + int(good[1])
            metrics[name]["paired"] += int(all(good))
    for values in metrics.values():
        values["conditional"] = values["hits"] / count if count else None
    return dict(accepted=count, coverage=count / use.size, **metrics)


def verify_scores(summary, actual, nearest, outputs, winner, keep, left):
    rows, midpoint, checks = {}, {}, {}
    for i, gap in enumerate(("15", "30", "60", "120")):
        scenes = slice(i * 768, (i + 1) * 768)
        left_half, exchanged = winner[scenes, 2].reshape(-1, 2).T
        kept = keep[scenes, 2]
        midpoint[gap] = dict(requests=768, ties=0, left_as_drawn=int((left_half == 0).sum()),
            left_exchanged=int((exchanged == 0).sum()), swapped=int((left_half != exchanged).sum()),
            refused=768-int(kept.sum()), reject_swapped=int((kept[::2] != kept[1::2]).sum()),
            mean_soft_imbalance=math.fsum(abs(x - (1-x)) for x in left[scenes]) / 768)
        want = nearest[scenes, 0]
        for j, angle in enumerate(summary["offsets"]):
            q = slice(2*j+1, 2*j+3) if j else slice(0, 2)
            visible = nearest[scenes, j]
            crossed = angle > int(gap) / 3
            match(visible, 1 - want if crossed else want)
            accepted = keep[scenes, q]
            wrong = int(np.count_nonzero(accepted & (winner[scenes, q] != want)))
            row = dict(scenes=768, requests=1536, ties=0, switched=1536 if crossed else 0,
                       accepted_wrong=wrong)
            for key in ("soft", "hard", "refuse", "reverse", "direct"):
                out = outputs["hard" if key == "refuse" else key]
                xy = out[scenes] if key == "direct" else out[scenes, q]
                mask = accepted if key == "refuse" else np.ones_like(accepted)
                row[key] = recount(xy, actual[scenes], want, visible, mask)
            rows.setdefault(str(angle), {})[gap] = row
        checks[gap] = {key: rows[key][gap]["hard"]["intended"]["paired"] >= 730
                       for key in ("0", "2", "-2")}
        checks[gap].update(coverage=rows["0"][gap]["refuse"]["accepted"] >= 1383,
                           midpoint=midpoint[gap]["refused"] >= 615)
    larger = checks["15"]["0"] and checks["30"]["0"]
    offsets = [0, -2, 2] + ([-7, 7, -14, 14] if larger else [])
    compare(summary, dict(source_sha256="be6e44e3e3c5496955d16cf8266b6cb74f952f056f015fa6452e897b562377f4",
                          source_seed=34001, replay_exact=True, limit=4., beta=12.,
                          offsets=offsets, rows=rows, midpoint=midpoint, checks=checks,
                          larger_released=larger, passed=all(all(c.values()) for c in checks.values())))
    print("Recounted intent, nearest targets, refusals, controls and all gates.")


def verify_viewer(path, d, summary):
    decoder = json.JSONDecoder()
    page = path.read_text()
    require(summary == decoder.raw_decode(page.split("const score=", 1)[1])[0], "Embedded summary")
    data = decoder.raw_decode(page.split(",data=", 1)[1])[0]
    for key in ("patches", "cues"):
        points = np.frombuffer(base64.b64decode(data[key]["data"]), np.uint8).reshape(-1, 3)
        positions = np.frombuffer(base64.b64decode(data[key]["edges"]), "<u4")
        pixels = np.zeros_like(d[key]).reshape(-1, 24, 24)
        frames = np.repeat(np.arange(len(pixels)), np.diff(positions).astype(int))
        pixels[frames, points[:, 1], points[:, 0]] = points[:, 2]
        match(pixels.reshape(d[key].shape), d[key])
    for key in ("actual", "angles", "headings"):
        match(data[key], d[key])
    for key in ("soft", "hard", "reverse", "direct", "margin", "left", "keep", "target", "visible"):
        dtype = np.uint8 if key in ("keep", "target", "visible") else "<f8"
        values = d["soft_gain"][:, :, 0] if key == "left" else d[key]
        match(np.frombuffer(base64.b64decode(data[key]), dtype), values.ravel())
    print("All embedded scores, positions, masks and rendered pixels match the evidence.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    path = args.directory
    summary = json.loads((path / "summary.json").read_text())
    require(hashlib.sha256(args.base.read_bytes()).hexdigest() == summary["source_sha256"], "Source hash")
    with np.load(args.base, allow_pickle=False) as archive:
        original = dict(archive)
    with np.load(path / "evidence.npz", allow_pickle=False) as archive:
        d = dict(archive)
    actual, nearest = verify_input(original, d, summary["offsets"])
    verify_scores(summary, actual, nearest, *predict(d))
    verify_viewer(path / "comparison.html", d, summary)


if __name__ == "__main__":
    main()
