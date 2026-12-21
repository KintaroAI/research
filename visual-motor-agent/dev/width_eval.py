"""Task 00236. Frozen CPU reconstruction at four visual code widths.

Each input is a real four-frame clip. Edge statistics use every decoded frame
rounded to bytes. Count both endpoint errors of every qualifying pair, including
repeated endpoints. Only the object detector reads the final frame alone.
"""
import argparse
import hashlib
import json
from math import sqrt
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

import composite_world as squares
import printed_check as P
import printed_objects as O
from printed_scores import passes
import width_train as W


THRESHOLD = 32
DOMAINS = ("court", "discs", "text")


def edge_counts(reference, prediction):
    """Integer sufficient statistics over [frame, row, column], without temporal or wraparound edges."""
    if (reference.ndim != 3 or reference.shape != prediction.shape or not reference.size
            or reference.dtype != np.uint8 or prediction.dtype != np.uint8):
        raise ValueError("Expected paired grayscale byte frames")
    pairs = edge_sse = aligned = contrast = sse = 0
    for i in range(0, len(reference), 256):
        x = reference[i:i+256].astype(np.int32)
        y = prediction[i:i+256].astype(np.int32)
        sq = (x-y)**2
        sse += int(sq.sum(dtype=np.int64))
        # First process neighbors along rows, then along columns.
        for axis in (2, 1):
            d = np.diff(x, axis=axis)
            mask = np.abs(d) >= THRESHOLD
            ref = d[mask]
            pred = np.diff(y, axis=axis)[mask]
            pairs += ref.size
            aligned += int((np.sign(ref)*pred).sum(dtype=np.int64))
            contrast += int(np.abs(ref).sum(dtype=np.int64))
            errors = sq.swapaxes(axis, 2)
            both = errors[:, :, :-1] + errors[:, :, 1:]
            edge_sse += int(both[mask.swapaxes(axis, 2)].sum(dtype=np.int64))
    return dict(frames=len(reference), pixels=reference.size, sse=sse, pairs=pairs,
                edge_pixels=2*pairs, edge_sse=edge_sse, aligned=aligned, contrast=contrast)


def pool(rows):
    """Pool sums before dividing so every measured pair in the world has equal weight."""
    row = {k: sum(r[k] for r in rows) for k in rows[0]}
    if not row["pairs"]:
        raise ValueError("No reference edges")
    row.update(clips=row["frames"]//4 if row["frames"] % 4 == 0 else None,
               rmse=sqrt(row["sse"]/row["pixels"]),
               edge_rmse=sqrt(row["edge_sse"]/row["edge_pixels"]),
               contrast_pct=100*row["aligned"]/row["contrast"])
    return row


def edges(reference, prediction):
    return pool([edge_counts(reference, prediction)])


def target(exam):
    e, s = exam.regular()
    clips = exam.frames[e[:, None], s[:, None]+np.arange(13, 17)]
    return clips.reshape(-1, 64, 64)


def moving(models, shared):
    """Match vm-00219 openings and object scores while also pooling complete-clip errors."""
    if tuple(O.E.EXAMS.values()) != O.OPEN or O.E.W.HOLD != 2:
        raise ValueError("Changed recorded exams or object criteria")
    records = {w: {k: {} for k in O.TARGETS.values()} for w in models}
    results = {w: {} for w in models}
    for domain, kind in O.TARGETS.items():
        totals = {w: [] for w in models}
        for name, seed in O.E.EXAMS.items():
            exam = O.recording(shared, domain, name)
            e, s = exam.regular()
            frames = target(exam)
            for w, model in models.items():
                decoded = P.reconstruct(model, frames, 0)
                totals[w].append(edge_counts(frames, decoded))
                row = O.measure(exam, e, s, decoded[3::4], kind)
                records[w][kind][str(seed)] = dict(row, hits=round(row["held"]*row["n"]))
            if len({r[kind][str(seed)]["n"] for r in records.values()}) != 1:
                raise ValueError("Eligible target counts changed")
        for w in models:
            results[w][domain] = pool(totals[w])
    return {w: O.summarize(r) for w, r in records.items()}, results


def transfer(models, previous):
    """Run the square-trained Dense reference only here. No square results enter the width decision."""
    dense, _, _, digest = P.initial(previous, "Solo", 1, "cpu")
    exam = squares.exam(1001, 3)
    saved = json.loads((previous / "Dense_s1" / "exam.json").read_text())
    fingerprint = hashlib.sha256(exam.frames).hexdigest()
    frames = target(exam)
    if saved["inputs"][3] != fingerprint or len(frames) != 128*4:
        raise ValueError("Unexpected square transfer recording")
    scores = {}
    for label, model in {**models, "Dense_s1": dense}.items():
        scores[str(label)] = edges(frames, P.reconstruct(model, frames, 0))
    return dict(recording=1001, assignment=3, frames_sha256=fingerprint, dense_sha256=digest, scores=scores)


def decision(widths):
    """Use the narrowest passing width at most 10% above the lowest passing mean edge RMSE."""
    passing = sorted(int(w) for w, row in widths.items() if row["passed"])
    errors = {int(w): row["mean_edge_rmse"] for w, row in widths.items()}
    best = min(passing, key=errors.get) if passing else None
    near = [w for w in passing if errors[w] <= 1.1*errors[best]]
    return dict(passing=passing, best=best, within_10pct=near, recommended=near[0] if near else None)


def training(models, vision, out):
    """Require the same frame digests and the exact ordered clip indices for every width."""
    starts = W.P.draws()
    common = dict(seed=1, cell=16, frames=W.P.HASHES, starts=W.P.digest(starts), domains=list(DOMAINS))
    hashes = {}
    for w, model in models.items():
        folder = vision if w == 64 else out / f"W{w}"
        info = json.loads((folder / "vision.json").read_text())
        if (any(info[k] != v for k, v in common.items()) or info["model"] != model.cfg
                or info["parameters"] != W.P.L.n_params(model) or model.cfg["code"] != w
                or model.training or model.clip != 4 or model.grid != 4
                or any(p.requires_grad or p.device.type != "cpu" for p in model.parameters())):
            raise ValueError(f"Expected matched, frozen CPU vision at width {w}")
        np.testing.assert_array_equal(starts, np.load(folder / "starts.npy", allow_pickle=False), strict=True)
        hashes[w] = hashlib.sha256((folder / "vision_40000.pt").read_bytes()).hexdigest()
    return dict(**common, clips=starts.size, updates=40000), hashes


def check_reference(vision, objects, text):
    expected = json.loads((vision / "letters.json").read_text())["checkpoints"]["40000"]
    prior = json.loads((vision / "objects.json").read_text())["scores"]["Learned_40000"]
    if expected != text or prior != objects:
        raise ValueError("Width 64 failed to reproduce the vm-00219 readings")


def evaluate(vision, out, shared, previous, corpus):
    models = {w: W.load(vision, out, w, tick=40000, device="cpu") for w in W.WIDTHS}
    inputs, hashes = training(models, vision, out)
    objects, results = moving(models, shared)
    train = P.corpus("train", corpus)
    # Edge quality uses consecutive unpadded clips. The separate glyph gate uses all four phases.
    frames = P.render(train[:4096], 16)
    widths = {}
    for w, model in models.items():
        text, _ = P.check(model, 16, train)
        text.update(codec=hashes[w], text_pass=passes(text))
        if w == 64:
            check_reference(vision, objects[w], text)
        for name in ("balanced", "prose"):
            t = text[name]["total"]
            text[name].update(accuracy=t["correct"]/t["total"], clear_accuracy=t["clear_correct"]/t["total"],
                              legible=t["clear"]/t["total"])
        results[w]["text"] = edges(frames, P.reconstruct(model, frames, 0))
        mean = fmean(results[w][d]["edge_rmse"] for d in DOMAINS)
        passed = text["text_pass"] and objects[w]["objects_pass"]
        widths[str(w)] = dict(width=w, parameters=W.P.L.n_params(model), code_bytes=16*w*4,
                              text=text, objects=objects[w], edges=results[w], passed=passed, mean_edge_rmse=mean)
        print(w, "mean edge RMSE", mean, "pass", passed, flush=True)
    return dict(training=inputs, edge_threshold=THRESHOLD, original_bytes=4*64*64, grid=4, clip_frames=4,
                widths=widths, decision=decision(widths), transfer=transfer(models, previous))


def main(vision, out, shared, previous, corpus):
    report = evaluate(vision, out, shared, previous, corpus)
    tmp = out / "width.tmp.json"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    tmp.replace(out / "width.json")
    print(report["decision"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("vision", "out", "shared", "previous"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=P.DEFAULT_CORPUS)
    torch.set_num_threads(4)
    main(**vars(parser.parse_args()))
