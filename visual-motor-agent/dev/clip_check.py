"""vm-00156 through vm-00158. Recount from raw distances with wm_measures and check the tables.

This deliberately does not import the code that computed the tables. Checkpoint counts, exam
seeds and the comparisons are taken from tasks 00170 through 00172. Also check the input stream.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import wm_measures as W


def check(out, ref, clips=None, frames=None):
    exams = ("work", "spare3001", "spare3002", "spare3003")
    arms = dict(BW=ref, Clip=out, Joint=out, SD=ref)
    pairs = [("Clip", "BW"), ("Joint", "Clip")]
    if frames is not None:
        if clips is None:
            raise ValueError("Supply --clips as well as --frames")
        arms = dict(Frame=frames, Swap=out, Joint=clips, Eight=out)
        pairs = [("Eight", "Swap")]
    elif clips is not None:
        arms = dict(BW=ref, Frame=out, Clip=clips, Joint=clips)
        pairs.extend([("Joint", "Frame"), ("Frame", "BW")])
    half = range(35000, 60001, 5000)
    with np.load(out / "summary.npz") as raw:
        data = dict(raw)
    for seed in (1, 2):
        streams = []
        for arm in arms:
            if arm == "SD":
                continue
            path = arms[arm] / f"{arm}_s{seed}/metrics.jsonl"
            logs = [json.loads(line) for line in path.read_text().splitlines()]
            np.testing.assert_array_equal([r["step"] for r in logs], np.arange(1000, 60001, 1000))
            streams.append([(r["pred_copy"], r["pred_mean"]) for r in logs])
            if not all(np.isfinite(list(r.values())).all() for r in logs):
                raise ValueError(f"Nonfinite values in {path}")
        for stream in streams[1:]:
            np.testing.assert_array_equal(stream, streams[0])

    scores = {}
    for ix, name in enumerate(exams):
        for arm in arms:
            base = arms[arm] / "exams" / name
            for seed in (1, 2):
                totals = {8: [], 16: []}
                for j, step in enumerate(half):
                    path = base / f"{arm}_s{seed}_{step}.npz"
                    with np.load(path) as f:
                        a = dict(f)
                    meta = json.loads(path.with_suffix(".json").read_text())
                    if meta["seed"] != (1001, 3001, 3002, 3003)[ix]:
                        raise ValueError(path)
                    loc = (ix, seed - 1, j)
                    regular = W.hold_summary(a["dist"], a["found"], a["kinds"])
                    centre = W.hold_summary(a["cdist"], a["cfound"], a["kinds"])
                    for k in ("food", "poison"):
                        for field, v in ((k, regular[k]["held"]), (k + "_lost", regular[k]["lost"]),
                                         (k + "_centre", centre[k]["held"]), ("first", meta["next"]["skill"])):
                            np.testing.assert_array_equal(data[f"{arm}_{field}"][loc], v)
                        if frames is not None:
                            mask = a["kinds"] == k
                            for t in range(5):
                                valid = a["cfound"][mask, :, t]
                                areas = a["area"][mask, :, t][valid]
                                np.testing.assert_equal(data[f"{arm}_{k}_area"][loc][t],
                                                        np.median(areas) if areas.size else np.nan)
                    for h in totals:
                        totals[h].append(regular["food"]["held"][h - 1])
                    if frames is not None:
                        food = a["kinds"] == "food"
                        for b, large in enumerate((False, True)):
                            group = (a["rad"][food] >= 9.5) == large
                            hits = a["found"][food][group] & (a["dist"][food][group] <= 2)
                            np.testing.assert_array_equal(data[f"{arm}_food_size"][loc][b], hits.mean(0))
                    if arm not in ("BW", "SD") and ix == 0:
                        length = 8 if arm == "Eight" else 4
                        assert a["rec_sq"].shape == (256, length)
                        np.testing.assert_array_equal(a["loop_sq"][:, length-1::length], a["still_sq"][:, length-1::length])
                        recon = W.hold_summary(a["rec_dist"], a["rec_found"], a["kinds"])
                        for k in ("food", "poison"):
                            np.testing.assert_array_equal(data[f"{arm}_{k}_rec"][loc], recon[k]["held"])
                        for label in ("loop", "still"):
                            ratio = np.average(a["sq"], 0) / np.average(a[label + "_sq"], 0)
                            np.testing.assert_allclose(data[f"{arm}_over_{label}"][loc], ratio)
                        for kind in (0, 1):
                            mask = a["pair_kind"] == kind
                            value = (a["right"][mask].sum() + a["tie"][mask].sum() / 2) / mask.sum()
                            np.testing.assert_equal(data[f"{arm}_direction"][loc][kind], value)
                for h, v in totals.items():
                    scores[arm, seed, name, h] = sum(v) / 6
    for h in (8, 16):
        if frames is not None:
            directions = []
            for arm in ("Frame", "Swap"):
                gap = [scores[arm, 2, name, h] - scores[arm, 1, name, h] for name in exams]
                signs = [1 if v >= .03 else -1 if v <= -.03 else 0 for v in gap]
                print(h, arm, "seed 2 vs 1", signs)
                directions.append(1 if signs.count(1) >= 3 else -1 if signs.count(-1) >= 3 else 0)
            print(h, "seed difference", {1: "recurs", -1: "reverses", 0: "unresolved"}[directions[0] * directions[1]])
        for left, right in pairs:
            signs = []
            for name in exams:
                d = [scores[left, seed, name, h] - scores[right, seed, name, h] for seed in (1, 2)]
                signs.append(1 if min(d) >= .03 else -1 if max(d) <= -.03 else 0)
            decision = "ahead" if signs.count(1) >= 3 else "behind" if signs.count(-1) >= 3 else "unresolved"
            print(h, left, "vs", right, signs, decision)
    print("Checked all 192 checkpoint and exam combinations against the project reader.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--clips", type=Path, help="results of vm-00156")
    p.add_argument("--frames", type=Path, help="for vm-00158, also supply the results of vm-00157")
    args = p.parse_args()
    check(args.out, args.reference, args.clips, args.frames)
