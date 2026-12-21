"""Tasks 00235 and 00238. Frozen team comparisons, chosen from past contests alone."""
import json

import numpy as np
import torch

from pages_train import DOMAIN, STEPS


def _metadata(folder):
    """The original 20-predictor fixtures may omit the bank size."""
    path = folder / "info.json"
    info = json.loads(path.read_text()) if path.exists() else {}
    size = info.setdefault("bank", 20)
    if type(size) is not int or size not in (4, 20):
        raise ValueError(f"Unsupported bank size in {path}")
    return info


def bank_size(folder):
    return _metadata(folder)["bank"]


def activity(folder):
    info = _metadata(folder)
    plan, size = np.asarray(info["episodes"]), info["bank"]
    with np.load(folder / "contests_180000.npz") as f:
        entrants, errors, origin = f["ids"], f["errors"][:, :3], f["origin"]
    with np.load(folder / "training_180000.npz") as f:
        starts, active = f["starts"], f["ids"]
    if any(x.dtype.kind not in "iu" or (x < 0).any() or (x >= size).any() for x in (entrants, active)):
        raise ValueError("Predictor ID outside the configured bank")
    ids = entrants[:, :3]
    winners = np.take_along_axis(ids, np.lexsort((ids, errors), axis=1)[:, :1], axis=1).ravel()
    results = {}
    for name, low, high in (("late", 150000, 180000), ("first", 150000, 165000), ("last", 165000, 180000)):
        results[name] = {}
        for d in DOMAIN:
            c = (plan[origin//500] == d) & (origin >= low) & (origin < high)
            u = (plan[starts//500] == d) & (starts >= low) & (starts < high)
            votes = np.bincount(winners[c], minlength=size)
            exposure = np.bincount(active[u].ravel(), minlength=size)
            if not c.any() or not u.any():
                raise ValueError("Incomplete contest history")
            results[name][d] = dict(wins=votes.tolist(), active=exposure.tolist(), contests=int(c.sum()),
                                    updates=int(u.sum()), team=np.argsort(-votes, kind="stable")[:3].tolist())
    return results


def teams(folder, tick):
    """Return checkpoint IDs, plus the fixed comparisons specified for this save."""
    if tick not in STEPS:
        raise ValueError("Unknown checkpoint")
    size = bank_size(folder)

    def selected(t):
        saved = torch.load(folder / f"{t}.pt", map_location="cpu", mmap=True, weights_only=True)
        active = saved["active"]
        if (saved["tick"] != t or active.shape != (3,) or active.unique().numel() != 3
                or any(type(i) is not int or not 0 <= i < size for i in active.tolist())):
            raise ValueError("Unexpected snapshot")
        return active.tolist()

    rows = {"selected": selected(tick)}
    if tick == 180000:
        rows.update({k: v["team"] for k, v in activity(folder)["late"].items()})
    if tick in (240000, 246000):
        rows["original"] = selected(180000)
    return rows
