"""Post hoc edge subsets on the shared 64-channel interface.

Run from dev/ with CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
No optimizer, no weight updates. A pair counts in exactly one primary subset.
The steady/changed cut is separate and spans the four real input frames.
"""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import width_check as W
from printed_train import load
from wm_measures import locate


def add(rows, key, keep, true, pred, sqerr, changing):
    a = rows[key]
    a["pairs"] += int(keep.sum())
    a["contrast"] += int(np.abs(true[keep]).sum())
    a["aligned"] += int((pred[keep] * np.sign(true[keep])).sum())
    a["edge_sse"] += int(sqerr[keep].sum())
    a["changed_pairs"] += int((changing & keep).sum())


def evaluate_pairs(rows, clips, decoded, label, body=None):
    # label is the age of each text ink pixel, or a material code for Discs.
    changed = np.broadcast_to(np.ptp(clips, axis=1, keepdims=True) != 0, clips.shape)
    ref = clips.astype(np.int32)
    out = decoded.astype(np.int32)
    sq = (out - ref) ** 2
    for axis in (-2, -1):

        def endpoints(x):
            a = x.swapaxes(-1, axis)
            return a[..., :-1], a[..., 1:]

        a, b = endpoints(ref)
        valid = np.abs(b - a) >= 32
        true = (b - a)[valid]
        a, b = endpoints(out)
        pred = (b - a)[valid]
        a, b = endpoints(sq)
        error = (a + b)[valid]
        a, b = endpoints(changed)
        moving = (a | b)[valid]
        args = true, pred, error, moving
        add(rows, "all", np.ones_like(moving), *args)
        add(rows, "steady", ~moving, *args)
        add(rows, "changed", moving, *args)
        left, right = endpoints(label)
        lo = np.minimum(left, right)[valid]
        hi = np.maximum(left, right)[valid]
        if body is None:
            assert (lo == -1).all() and (hi >= 0).all() and (hi <= 15).all()
            add(rows, "new", hi == 0, *args)
            add(rows, "old", hi > 0, *args)
            for age in range(16):
                add(rows, f"age_{age}", hi == age, *args)
        else:
            food = (lo == 0) & (hi == 1)
            checker = (lo == 0) & (hi == 2)
            dot = hi == 3
            assert (food | checker | dot).all()
            a, b = endpoints(body)
            interior = (a == b)[valid]
            for key, mask in (("food", food), ("checker", checker), ("dot", dot)):
                add(rows, key, mask, *args)
                add(rows, key + "_steady", mask & ~moving, *args)
                add(rows, key + "_changed", mask & moving, *args)
            add(rows, "checker_interior", checker & interior, *args)
            add(rows, "checker_rim", checker & ~interior, *args)
            add(rows, "dot_plain", dot & (lo == 0), *args)
            add(rows, "dot_mixed", dot & (lo != 0), *args)


def summarize(rows, original, groups):
    all_edges = rows["all"]
    for k in ("pairs", "contrast", "aligned", "edge_sse"):
        assert all_edges[k] == original[k], (k, all_edges[k], original[k])
    for parts in groups + [("changed", "steady")]:
        assert sum((rows[k] for k in parts), Counter()) == all_edges, parts
    result = {}
    for key, value in rows.items():
        r = dict(value)
        r["share_pct"] = 100 * r["pairs"] / all_edges["pairs"]
        r["contrast_pct"] = 100 * r["aligned"] / r["contrast"] if r["contrast"] else None
        r["edge_rmse"] = math.sqrt(r["edge_sse"] / (2 * r["pairs"])) if r["pairs"] else None
        result[key] = r
    return result


def letters(model, corpus, original):
    raw = corpus.read_bytes()
    assert W.digest(raw) == W.CORPUS_SHA256
    labels = [W.ALPHABET.index(c) for c in raw[:4096].decode("ascii")]
    clips = W.pages(labels).reshape(-1, 4, 64, 64)
    decoded = W.reconstruct(model, clips)
    rows = defaultdict(Counter)
    y, x = np.indices((64, 64))
    cell = y // 16 * 4 + x // 16
    for i in range(0, len(clips), 64):
        frames = clips[i : i + 64]
        positions = np.arange(i * 4, (i + len(frames)) * 4).reshape(-1, 4, 1, 1) % 16
        age = np.where(frames == W.INK, positions - cell, -1)
        evaluate_pairs(rows, frames, decoded[i : i + 64], age)
    return summarize(rows, original, [("new", "old"), tuple("age_" + str(k) for k in range(16))])


def discs(model, shared, original):
    rows = defaultdict(Counter)
    offsets = []
    for rec in W.OPEN:
        exam, positions, _ = W.motion_reference(shared, "discs", rec)
        episodes, origins = positions["episodes"], positions["origins"]
        clips = exam.frames[episodes[:, None], origins[:, None] + np.arange(13, 17)]
        decoded = W.reconstruct(model, clips)
        for i in range(0, len(clips), 64):
            q = clips[i : i + 64]
            pred = decoded[i : i + 64]
            e = np.repeat(episodes[i : i + 64], 4)
            t = (origins[i : i + 64, None] + np.arange(13, 17)).ravel()
            truth = q.reshape(-1, 64, 64)
            assert exam.cfg.bg == 21 and exam.cfg.grey == 94
            # Unpainted pixels of a poison disc can contain background or dots.
            label = np.where(truth == exam.cfg.bg, 0, 3).astype(np.int8)
            body = np.zeros_like(label)
            things = exam.things(e, t)
            for k, obj in enumerate(things, 1):
                inside = obj["shape"]
                assert not body[inside].any()
                body[inside] = k
                paint = inside & obj["paintable"]
                assert (truth[paint] == 94).all()
                label[paint] = 1 if obj["kind"] == "food" else 2
                if obj["kind"] == "food":
                    shift, gain = locate(pred.reshape(-1, 64, 64), obj)
                    offsets.append(np.where((gain > 0)[:, None], shift, 100).reshape(-1, 4, 2))
            evaluate_pairs(rows, q, pred, label.reshape(q.shape), body.reshape(q.shape))
        del exam
    shift = np.concatenate(offsets)
    valid = shift[..., 0] != 100
    d2 = np.square(shift).sum(-1)
    errors = []
    for j in range(4):
        errors.append(
            dict(
                n=len(shift),
                exact=int((d2[:, j] == 0).sum()),
                within2=int((d2[:, j] <= 4).sum()),
                missing=int((~valid[:, j]).sum()),
            )
        )
    ok = valid[:, 1:] & valid[:, :-1]
    change = (np.diff(shift, axis=1) != 0).any(-1) & ok
    jitter = dict(paired=int(ok.sum()), changed_offset=int(change.sum()))
    return (
        summarize(
            rows,
            original,
            [("food", "checker", "dot"), ("food", "checker_interior", "checker_rim", "dot_plain", "dot_mixed")],
        ),
        dict(offsets_per_frame=errors, adjacent=jitter),
    )


def main(out, vision, shared, corpus, width):
    model = load(vision, 40000, "cpu")
    ref = json.loads(width.read_text())["widths"]["64"]
    assert W.digest((vision / "vision_40000.pt").read_bytes()) == ref["text"]["codec"]
    text = letters(model, corpus, ref["edges"]["text"])
    print("text", text["all"], text["new"], text["old"], flush=True)
    disc, offset = discs(model, shared, ref["edges"]["discs"])
    result = dict(text=text, discs=disc, food=offset)
    print("discs", disc, "food", offset, flush=True)
    (out / "split.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "vision", "shared", "corpus", "width"):
        p.add_argument("--" + key, type=Path, required=True)
    torch.set_num_threads(4)
    main(**vars(p.parse_args()))
