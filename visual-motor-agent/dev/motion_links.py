"""Task 00223. Explain routing handoffs using the observed pixels and saved first-pass choices.

This is an exploratory breakdown on the same targets as adjusted retention.
With a split object, the change in a neighboring tile can be part of that
object too. The test asks only whether the prior *center tile* was followed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import motion_model as M
import motion_tracking as T
from composite_eval import observed


def handoffs(tiles, parent, linked, age, before):
    """Five mutually exclusive outcomes, indexed by start, transition and target."""
    current = tiles[:, 1:]
    source = np.take_along_axis(parent, current, axis=2)
    exists = np.take_along_axis(linked, current, axis=2)
    held = np.take_along_axis(age[:, 1:], current, axis=2) > 0
    center = source == tiles[:, :-1]
    # At the earlier endpoint the fully visible target fills a 7 x 7 square.
    # Intersect this square with the inclusive pixel bounds of the linked tile.
    corner = 16*np.stack((source % 4, source//4), axis=-1)
    edge = ((before + T.W.HALF >= corner) & (before - T.W.HALF <= corner+15)).all(-1)
    return dict(no_link=~exists, other_part=exists & ~center & edge,
                outside=exists & ~center & ~edge, expired=exists & center & ~held,
                inherited=exists & center & held)


def explain(out, seed):
    def saved(arm):
        with np.load(out / f"{arm}_s{seed}" / "forecast_60000.npz", allow_pickle=False) as record:
            return record["paths"][:, :, :, :6]

    fresh, actual = saved("Motion"), saved("Persist")
    index = T.index()
    masks = T.subsets(index)
    rows = []
    for i, rec in enumerate(T.RECORDINGS):
        row = []
        for perm in T.UNSEEN:
            exam = T.W.exam(rec, perm)
            episode, origin = exam.regular()
            before = exam.xy[episode[:, None], origin[:, None]+np.arange(-20, 0, 4)]
            pixels = torch.from_numpy(observed(exam))
            _, changes, active = M.cues(pixels, M.coordinates())
            parent, linked = M.links(changes, active)
            ids, age = M.allocate(torch.from_numpy(fresh[i, perm]).long(), parent, linked, True)
            np.testing.assert_array_equal(ids.numpy(), actual[i, perm])
            states = handoffs(index.tile[i], parent.numpy(), linked.numpy(), age.numpy()[..., 0], before)
            np.testing.assert_array_equal(sum(states.values()), np.ones_like(states["no_link"], int))
            row.append(states)
        rows.append(row)
    rates = {}
    for cond in ("cross", "stay"):
        mask = masks["pooled4"][cond]["paired"]
        rates[cond] = {}
        for key in rows[0][0]:
            values = np.asarray([[entry[key] for entry in row] for row in rows])
            rates[cond][key] = T.rate(values, mask)
        print(cond, " ".join(f"{k} {v:.2%}" for k, v in rates[cond].items()))
    return rates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    rates = explain(args.out, args.seed)
    (args.out / f"links_s{args.seed}.json").write_text(json.dumps(rates, indent=2) + "\n")
