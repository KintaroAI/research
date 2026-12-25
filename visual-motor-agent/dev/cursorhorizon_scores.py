"""Task 00451. For how long are the imagined moves, objects and full boards correct?"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cursorhorizon import decode, images, templates
import shared_vision


def horizon(prefix, valid):
    den = valid.sum(0)
    passes = (den >= 30) & (10*prefix.sum(0) >= 9*den)
    return int(np.logical_and.accumulate(passes).sum())


def score(data, positions, control):
    actual, valid, hit = data["actual"], data["valid"], data["hit"]
    match = positions == actual[:, 1:]
    correct = valid & (data["actions"] != b"?") & match.all(-1)
    prefix = np.logical_and.accumulate(correct, axis=1)
    moving = valid & (actual[:, :-1, 0] != actual[:, 1:, 0])
    still = valid & ~moving
    cursor = valid & match[:, :, 0]
    cursor_prefix = np.logical_and.accumulate(cursor, axis=1)
    rows = dict(eligible=valid, exact=correct, uninterrupted=prefix, cursor=cursor,
                uninterrupted_cursor=cursor_prefix, target=valid & match[:, :, 1],
                obstacle=valid & match[:, :, 2], moving=moving, moving_exact=moving & correct,
                stationary=still, stationary_exact=still & correct)
    return dict(horizon=horizon(prefix, valid), cursor_horizon=horizon(cursor_prefix, valid),
                control_exact=int((control == actual[:, 0]).all(-1).sum()),
                hits_with_exact_path=int(((hit > 0) & (prefix.sum(1) == hit-1)).sum()),
                by_step={k: mask.sum(0).tolist() for k, mask in rows.items()})


@torch.inference_mode()
def reconstruction(starts, vision):
    """Control for reader error on real boards before applying any dynamics."""
    codec = shared_vision.load("cpu", folder=vision)
    frames = torch.from_numpy(images(starts)).unsqueeze(1).repeat(1, 4, 1, 1)
    return torch.cat([(255*codec.paint(codec.codes(batch))).round().clamp(0, 255).byte()
                      for batch in frames.split(64)]).numpy()


def summarize(out, vision):
    with np.load(out/"dreams.npz", allow_pickle=False) as f:
        d = {k: f[k] for k in f.files if k != "predictions"}
    boards = reconstruction(d["starts"], vision)
    raw = decode(boards, templates())
    calibrated = decode(boards, d["bank"])
    summary = {}
    for group in (b"empty", b"clear", b"blocked"):
        rows = d["group"] == group
        trials = {k: v[rows] for k, v in d.items() if k != "bank"}
        hit = trials["hit"]
        valid, actions = trials["valid"], trials["actions"]
        actual = trials["actual"]
        stationary = valid & (actual[:, :-1, 0] == actual[:, 1:, 0])
        collisions = stationary & (actions != b"C") & (actions != b"?")
        summary[group.decode()] = dict(
            games=int(rows.sum()), hits=int((hit > 0).sum()), hits_by_step=np.bincount(hit, minlength=13)[1:].tolist(),
            reached=int((actual[:, :, 0] == actual[:, :, 1]).any(1).sum()),
            unreadable=int(((actions == b"?") & valid).sum()), wrong_clicks=int(((actions == b"C") & valid).sum()),
            collisions=int(collisions.sum()), raw=score(trials, trials["decoded"], raw[rows]),
            calibrated=score(trials, trials["calibrated"], calibrated[rows]))
    (out/"summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True)+"\n")
    for name, row in summary.items():
        print(name, row["hits"], "hits,", row["calibrated"]["horizon"], "steps")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision"):
        parser.add_argument("--"+name, type=Path, required=True)
    summarize(**vars(parser.parse_args()))
