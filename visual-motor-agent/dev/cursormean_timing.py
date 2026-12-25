"""Task 00445. How much disagreement actually fell inside the hit windows?"""
import argparse
import json
from pathlib import Path

import numpy as np

from cursor_check import require
from cursormean_train import MEAN, TEACHERS
from folio_eval import archive
from ratecontrol_check import manifest, verified


def phases(hits, terms, penalty):
    """Count a renewed window's hit just once. Hold forecasts fixed when reweighting."""
    n = len(hits)
    require(n > 0 and hits.dtype == bool and hits.shape == penalty.shape == (n,)
            and terms.shape == (n, 2), "Mismatched decisions")
    require(np.isfinite(terms).all() and (terms >= 0).all() and
            np.isfinite(penalty).all() and (penalty >= 0).all(), "Invalid objective")
    windows = np.convolve(hits, np.ones(4, dtype=int))[:n] > 0
    errors = terms.astype(np.float64).sum(1)
    result = {}
    for name, mask in (("hit", hits), ("following", windows & ~hits), ("outside", ~windows)):
        count = int(mask.sum())
        result[name] = dict(count=count, disagreement=float(errors[mask].mean()) if count else None,
                            weighted_sum=float((errors[mask]*penalty[mask]).sum()))
    result["actual"] = float((errors*penalty).mean())
    result["uniform"] = float(errors.mean()*np.float32(MEAN))
    return result


def run(out, teachers):
    scores = json.loads((out/"summary.json").read_text())["arms"]
    files = manifest(teachers, TEACHERS)
    results = {}
    for arm in ("Slow", "Reward", "Mean"):
        name = f"arms/{arm}/stream.npz"
        source = out/name if arm == "Mean" else verified(teachers, files, name)
        with np.load(source, allow_pickle=False) as data:
            before = data["before"]
            hits = (data["actions"] == b"C") & (before[:, 0] == before[:, 1])
            row = phases(hits, data["teacher_loss"], data["penalty"])
        ref = scores[arm]
        require(row["hit"]["count"] == ref["live"]["all"]["hits"], "Unexpected click count")
        if arm == "Reward":
            require(row["following"]["count"] == ref["exposure"]["following"], "Wrong window")
        np.testing.assert_allclose(row["actual"], ref["teacher"]["all"]["weighted"], rtol=1e-12)
        results[arm] = row
    archive(out/"timing.json", results, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "teachers"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
