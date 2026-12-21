"""Task 00234. CPU reconstruction of real +13…+16 clips on the four open recordings."""
import argparse
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from consolidation_eval import env
from fixed_mask_reconstruction import measure
import printed_check as P
from printed_exam import OPEN
import regular_wm
import worlds_eval as E


TARGETS = {"court": "ball", "discs": "food"}
THRESHOLD = .90


def references(previous, shared):
    """Use the same Dense and Shared checkpoints as the printed character checks."""
    models = {"Original": None}
    for seed in (1, 2):
        models[f"Dense_s{seed}"] = P.initial(previous, "Solo", seed, "cpu")[0]
        path = shared / f"Shared_s{seed}" / "ckpt_00240000.pt"
        model = regular_wm.load(path, device="cpu").eval().requires_grad_(False)
        if model.block != 8 or model.cfg["perturb"] != "mask":
            raise ValueError(f"Unexpected Shared model at {path}")
        models[f"Shared_s{seed}"] = model
    return models


def recording(shared, domain, name):
    """Require both the frames and all 256 origins of the original Shared exam."""
    exam = E.exam_for(env(domain), name)
    e, s = exam.regular()
    path = shared / "exams" / domain / name / "Shared_s1_240000"
    meta = json.loads(path.with_suffix(".json").read_text())
    if (meta["frames"] != E.fingerprint(exam) or exam.seed != meta["seed"]
            or exam.seed != E.EXAMS[name] or len(e) != 256):
        raise ValueError(f"Unexpected recording for {domain} {name}")
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
        np.testing.assert_array_equal(e, data["e"])
        np.testing.assert_array_equal(s, data["s"])
    return exam


@torch.inference_mode()
def score(models, exam, kind):
    """Only the last frame of each target clip reaches the existing +16 detector."""
    e, s = exam.regular()
    clips = exam.frames[e[:, None], s[:, None] + np.arange(13, 17)]
    rows = {}
    for label, model in models.items():
        if model is None:
            frame = clips[:, -1]
        else:
            if model.clip != 4 or model.training or any(p.requires_grad for p in model.parameters()):
                raise ValueError("Expected a frozen four-frame codec")
            frame = P.reconstruct(model, clips.reshape(-1, 64, 64), phase=0)[3::4]
        row = measure(exam, e, s, frame, kind)
        rows[label] = dict(row, hits=round(row["held"] * row["n"]))
    if len({r["n"] for r in rows.values()}) != 1:
        raise ValueError("Eligible target counts changed across reconstructions")
    return rows


def summarize(records):
    """Give each recording equal weight even when the ball is occasionally absent."""
    result = {}
    for kind in TARGETS.values():
        rows = records[kind]
        if set(rows) != set(map(str, OPEN)):
            raise ValueError("Expected all four open recordings")
        result[kind] = dict(held=fmean(r["held"] for r in rows.values()),
                            lost=fmean(r["lost"] for r in rows.values()), recordings=rows)
    result["objects_pass"] = all(result[kind]["held"] >= THRESHOLD for kind in TARGETS.values())
    return result


def evaluate(models, shared):
    if tuple(E.EXAMS.values()) != OPEN or E.W.HOLD != 2:
        raise ValueError("Open recordings or recovery radius changed")
    records = {label: {k: {} for k in TARGETS.values()} for label in models}
    for domain, kind in TARGETS.items():
        for name, seed in E.EXAMS.items():
            rows = score(models, recording(shared, domain, name), kind)
            for label, row in rows.items():
                records[label][kind][str(seed)] = row
    return dict(horizon=16, radius_px=E.W.HOLD, threshold=THRESHOLD, recordings=list(OPEN),
                scores={label: summarize(rows) for label, rows in records.items()})


def main(previous, shared, out):
    from printed_train import SAVES, load

    models = references(previous, shared)
    for tick in SAVES:
        models[f"Learned_{tick}"] = load(out, tick, "cpu")
    report = evaluate(models, shared)
    tmp = out / "objects.tmp"
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(out / "objects.json")
    for label, row in report["scores"].items():
        print(label, "ball", row["ball"]["held"], "food", row["food"]["held"], "pass", row["objects_pass"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("previous", "shared", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    torch.set_num_threads(4)
    main(**vars(parser.parse_args()))
