"""Task 00235. Frozen team comparisons, chosen from past contests alone."""
import json

import numpy as np
import torch

from pages_train import DOMAIN, STEPS


def activity(folder):
    plan = np.asarray(json.loads((folder / "info.json").read_text())["episodes"])
    with np.load(folder / "contests_180000.npz") as f:
        ids, errors, origin = f["ids"][:, :3], f["errors"][:, :3], f["origin"]
    with np.load(folder / "training_180000.npz") as f:
        starts, active = f["starts"], f["ids"]
    winners = np.take_along_axis(ids, np.lexsort((ids, errors), axis=1)[:, :1], axis=1).ravel()
    results = {}
    for name, low, high in (("late", 150000, 180000), ("first", 150000, 165000), ("last", 165000, 180000)):
        results[name] = {}
        for d in DOMAIN:
            c = (plan[origin//500] == d) & (origin >= low) & (origin < high)
            u = (plan[starts//500] == d) & (starts >= low) & (starts < high)
            votes = np.bincount(winners[c], minlength=20)
            exposure = np.bincount(active[u].ravel(), minlength=20)
            if not c.any() or not u.any():
                raise ValueError("Incomplete contest history")
            results[name][d] = dict(wins=votes.tolist(), active=exposure.tolist(), contests=int(c.sum()),
                                    updates=int(u.sum()), team=np.argsort(-votes, kind="stable")[:3].tolist())
    return results


def teams(folder, tick):
    """Return checkpoint IDs, plus the fixed comparisons specified for this save."""
    if tick not in STEPS:
        raise ValueError("Unknown checkpoint")

    def selected(t):
        saved = torch.load(folder / f"{t}.pt", map_location="cpu", mmap=True, weights_only=True)
        if saved["tick"] != t or saved["active"].shape != (3,) or saved["active"].unique().numel() != 3:
            raise ValueError("Unexpected snapshot")
        return saved["active"].tolist()

    rows = {"selected": selected(tick)}
    if tick == 180000:
        rows.update({k: v["team"] for k, v in activity(folder)["late"].items()})
    if tick in (240000, 246000):
        rows["original"] = selected(180000)
    return rows
