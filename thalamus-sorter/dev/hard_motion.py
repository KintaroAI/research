"""ts-00035. Forecast after a controlled change to the preceding cue. No fitting."""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

import cue_motion as cm

SHA = "be6e44e3e3c5496955d16cf8266b6cb74f952f056f015fa6452e897b562377f4"
FIRST = (0, -2, 2)
LARGE = (-7, 7, -14, 14)
LIMIT = 4.


def read_base(path):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != SHA:
        raise ValueError("Wrong ts-00034 archive")
    with np.load(io.BytesIO(content), allow_pickle=False) as archive:
        base = {key: archive[key] for key in (
            "weights", "patches", "gap", "cues", "cue_state", "angles", "headings",
            "actual", "first", "target", "cue_motion", "local_motion",
            "Match_gain", "Match_xy", "Direct_xy")}
    base["weights"].flags.writeable = False
    return base


def identical(new, old, name):
    if new.shape != old.shape or new.dtype != old.dtype or new.tobytes() != old.tobytes():
        raise ValueError("Changed " + name)


def rotate(base, offset):
    """The renderer can access the original trajectory. The matcher only gets pixels."""
    cues = base["cues"][:, :2].copy()
    state = base["cue_state"][:, :2]
    sign = (1 - 2 * base["first"])[:, None] * np.array([1, -1])
    heading = (base["headings"][:, :2] + sign * offset) % 360
    radians = np.deg2rad(heading)
    speed = np.linalg.norm(state[:, :, 2:4], axis=2)
    previous = state[:, :, :2] - speed[:, :, None] * np.stack(
        (np.cos(radians), np.sin(radians)), axis=2)
    delta = cm.XY - previous[:, :, None, None, :]
    coverage = (2.3 - np.sqrt((delta * delta).sum(-1))).clip(0, 1)
    cues[:, :, 0] = np.rint(coverage * state[:, :, 4, None, None]).astype(np.uint8)
    identical(cues[:, :, 1], base["cues"][:, :2, 1], "last cue frame")
    return cues, heading


def encode(images, weights):
    if images.ndim != 5 or images.shape[2:] != (2, 24, 24):
        raise ValueError("Expected exactly two observations per window")
    features = cm.products(images.reshape(-1, 2, 24, 24)).reshape(*images.shape[:2], 81)
    return features, features @ weights.T


def observe(patches, weights):
    if patches.shape[1:] != (2, 2, 24, 24):
        raise ValueError("Expected two windows of two observations")
    scene = np.stack((patches, patches[:, ::-1]), axis=1).reshape(-1, 2, 2, 24, 24)
    features, local = encode(scene, weights)
    centers = cm.centroid(scene[:, :, 1].reshape(-1, 24, 24)).reshape(-1, 2, 2)
    centers[:, 1, 0] += cm.SIZE
    return local, centers, features


def decisions(motion, local):
    scores = np.einsum("bqd,bld->bql", cm.unit(motion), cm.unit(local))
    hard = np.eye(2)[scores.argmax(2)]
    distances = np.rad2deg(np.arccos(scores.clip(-1, 1)))
    margin = np.abs(distances[:, :, 0] - distances[:, :, 1])
    valid = np.any(motion != 0, axis=2) & np.any(local != 0, axis=2).all(1)[:, None]
    keep = valid & (margin > LIMIT)
    return dict(soft_gain=cm.gains(motion, local), hard_gain=hard, margin=margin,
                keep=keep, tie=scores[:, :, 0] == scores[:, :, 1])


def forecast(cues, observed, weights):
    local, centers, features = observed
    _, motion = encode(np.repeat(cues, 2, axis=0), weights)
    info = decisions(motion, local)
    info["cue_motion"] = motion
    for label, gains in (("soft", info["soft_gain"]), ("hard", info["hard_gain"]),
                         ("reverse", info["hard_gain"][:, :, ::-1])):
        info[label] = cm.predict(*cm.pool(centers, features, gains), weights)
    # The refusal condition reuses the accepted hard outputs. A false mask
    # means no position was emitted, even if the hard control has a position.
    return info


def visible_targets(angles, heading):
    distance = np.abs((angles[:, None, :] - heading[:, :, None] + 180) % 360 - 180)
    if (distance[:, :, 0] == distance[:, :, 1]).any():
        raise ValueError("Midpoint should not be scored")
    ids = np.repeat(distance.argmin(2), 2, axis=0)
    ids[1::2] = 1 - ids[1::2]
    return ids


def rate(hits, count):
    return int(hits) / int(count) if count else None


def counts(xy, actual, intended, visible, keep):
    row = dict(accepted=int(keep.sum()), coverage=float(keep.mean()))
    for name, target in (("intended", intended), ("visible", visible)):
        centers = actual[np.arange(len(actual))[:, None], target]
        hit = (np.linalg.norm(xy - centers, axis=2) <= 1) & keep
        row[name] = dict(hits=int(hit.sum()), paired=int(hit.all(1).sum()),
                         conditional=rate(hit.sum(), keep.sum()))
    return row


def stats(gaps, data, direct, actual, intended, visible):
    n = len(actual)
    chosen = data["hard_gain"][:, :, 1].astype(int)
    result = {}
    for gap in cm.GAPS:
        mask = np.repeat(gaps == gap, 2)
        keep = data["keep"][mask]
        diff = chosen[mask] != intended[mask]
        row = dict(scenes=int(mask.sum()), requests=int(keep.size),
                   ties=int(data["tie"][mask].sum()),
                   switched=int((intended[mask] != visible[mask]).sum()),
                   accepted_wrong=int((diff & keep).sum()))
        for mode in ("soft", "hard", "refuse", "reverse", "direct"):
            xy = direct if mode == "direct" else data["hard" if mode == "refuse" else mode]
            if len(xy) != n:
                raise ValueError("Lost an arrangement")
            use = keep if mode == "refuse" else np.ones_like(keep)
            row[mode] = counts(xy[mask], actual[mask], intended[mask], visible[mask], use)
        result[str(gap)] = row
    return result


def midpoint(gaps, data):
    result = {}
    for gap in cm.GAPS:
        idx = np.repeat(gaps == gap, 2)
        left = data["hard_gain"][idx, 2, 0] == 1
        keep = data["keep"][idx, 2]
        result[str(gap)] = dict(requests=len(left), ties=int(data["tie"][idx, 2].sum()),
            left_as_drawn=int(left[::2].sum()), left_exchanged=int(left[1::2].sum()),
            swapped=int((left[::2] != left[1::2]).sum()), refused=int((~keep).sum()),
            reject_swapped=int((keep[::2] != keep[1::2]).sum()),
            mean_soft_imbalance=float(np.abs(2 * data["soft_gain"][idx, 2, 0] - 1).mean()))
    return result


def allow_larger(rows):
    return all(100 * rows[g]["hard"]["intended"]["paired"] > 95 * rows[g]["scenes"]
               for g in ("15", "30"))


def gates(rows, mid):
    checks = {}
    for gap in mid:
        clean = rows["0"][gap]
        checks[gap] = {str(j): 100 * rows[str(j)][gap]["hard"]["intended"]["paired"]
                      >= 95 * clean["scenes"] for j in FIRST}
        checks[gap].update(coverage=100 * clean["refuse"]["accepted"] >= 90 * clean["requests"],
                           midpoint=100 * mid[gap]["refused"] >= 80 * mid[gap]["requests"])
    return checks


def experiment(base):
    W = base["weights"]
    frozen = W.copy()
    observed = observe(base["patches"][:, :, :2], W)
    raw = {key: base[key] for key in ("gap", "patches", "weights", "angles", "actual", "target")}
    raw["local_motion"] = observed[0]
    identical(raw["local_motion"], base["local_motion"], "local motions")
    original = forecast(base["cues"], observed, W)
    for key, archived in (("cue_motion", "cue_motion"), ("soft_gain", "Match_gain"),
                          ("soft", "Match_xy")):
        identical(original[key], base[archived], key)
    direct = cm.predict(*cm.pool(observed[1], observed[2], np.eye(2)[raw["target"]]), W)
    identical(direct, base["Direct_xy"], "direct control")
    identical(W, frozen, "weights")
    raw["direct"] = direct
    mid = midpoint(raw["gap"], original)
    # Preserve the full original query order first, including midpoint at index 2.
    groups = [dict(original, cues=base["cues"], headings=base["headings"])]
    visible = []
    rows = {}

    def condition(change):
        if change == 0:
            result = {k: v[:, :2] for k, v in original.items()}
            heading = base["headings"][:, :2]
        else:
            cues, heading = rotate(base, change)
            result = forecast(cues, observed, W)
            groups.append(dict(result, cues=cues, headings=heading))
        nearest = visible_targets(raw["angles"], heading)
        visible.append(nearest)
        if change == 0:
            identical(nearest, raw["target"], "clean intended side")
        rows[str(change)] = stats(raw["gap"], result, direct, raw["actual"], raw["target"], nearest)

    for change in FIRST:
        condition(change)
    checks = gates(rows, mid)
    released = allow_larger(rows["0"])
    if released:
        for change in LARGE:
            condition(change)
    identical(W, frozen, "weights")
    for key in groups[0]:
        raw[key] = np.concatenate([d[key] for d in groups], axis=1)
    raw["visible"] = np.stack(visible, axis=1)
    report = dict(source_sha256=SHA, source_seed=cm.SEED, replay_exact=True, limit=LIMIT,
                  beta=cm.BETA, offsets=list(map(int, rows)), rows=rows, midpoint=mid,
                  larger_released=released, checks=checks,
                  passed=released and all(all(v.values()) for v in checks.values()))
    return report, raw


def gallery(report, raw):
    def encode_float(x):
        return cm.b64(x.astype("<f8").tobytes())

    data = dict(patches=cm.raster(raw["patches"]), cues=cm.raster(raw["cues"]),
                left=encode_float(raw["soft_gain"][:, :, 0]))
    for key in ("soft", "hard", "reverse", "direct", "margin"):
        data[key] = encode_float(raw[key])
    for key in ("keep", "target", "visible"):
        data[key] = cm.b64(raw[key].astype(np.uint8).tobytes())
    for key in ("actual", "angles", "headings"):
        data[key] = raw[key].tolist()

    def compact(x):
        return json.dumps(x, separators=(",", ":"), allow_nan=False)

    page = Path(__file__).with_name("hard_motion.html.in").read_text()
    return page.replace("__RESULTS__", compact(report)).replace("__DATA__", compact(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--verify", type=Path)
    args = parser.parse_args()
    report, raw = experiment(read_base(args.base))
    archive = io.BytesIO()
    np.savez_compressed(archive, **raw)
    files = {"summary.json": (json.dumps(report, indent=2, allow_nan=False) + "\n").encode(),
             "evidence.npz": archive.getvalue(), "comparison.html": gallery(report, raw).encode()}
    files["SHA256SUMS"] = "".join(f"{hashlib.sha256(v).hexdigest()}  {k}\n"
                                  for k, v in files.items()).encode()
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for key, content in files.items():
            with (args.out / key).open("xb") as f:
                f.write(content)
        print("Saved", args.out)
    else:
        for key, content in files.items():
            if (args.verify / key).read_bytes() != content:
                raise RuntimeError("Different bytes for " + key)
        print("Byte-identical reproduction of all artifacts")
    print("Exact replay passed. Larger perturbations enabled", report["larger_released"])
    for gap, checks in report["checks"].items():
        print(gap, "degrees", checks)
    print("Pass" if report["passed"] else "Failed gate")


if __name__ == "__main__":
    main()
