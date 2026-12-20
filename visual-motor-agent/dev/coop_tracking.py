"""Task 00224. Compare route handoffs, agreement across split squares and false mergers.

Use all six observed grid endpoints for pair and split measures. A qualifying
center is fully visible and alone in its center tile. Compare each unordered
pair of qualifying centers. For +16 accuracy count each qualifying target once,
using its nearest qualifying neighbor at the final observation and requiring at
least half the target visible at +16. No neighbor means no proximity reading.

Counts per recording precede the repeats across assignments, saves and models.
Pool cases within each recording and assignment, then average rates equally
across recordings, the three unseen assignments and the six late saves.
"""
import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

import coop_model
import motion_tracking as T


COMPONENT = {"near_pair": "near_component", "far_pair": "far_component",
             "split_edge": "split_edge_component", "split_object": "split_object_component"}


class Cases(NamedTuple):
    centers: np.ndarray   # tile pair encoded as 16*source + destination
    edges: np.ndarray     # four potential edges per square, flattened
    masks: dict


def cases(xy, visible, idx):
    """Geometry shared by assignments. Axes are recording, origin, grid, object."""
    a, b = np.triu_indices(3, 1)
    centers = 16*idx.tile[..., a] + idx.tile[..., b]
    valid = idx.clear[..., a] & idx.clear[..., b]
    near = valid & (np.square(xy[..., a, :]-xy[..., b, :]).sum(-1) <= 16**2)
    incidence = (a[:, None] == np.arange(3)) | (b[:, None] == np.arange(3))

    def targets(pairs):
        return (pairs[:, :, -1:, :, None] & incidence).any(-2) & idx.eligible16[:, :, None]

    close = targets(near)
    # A visible square spans at most two tile rows and two tile columns.
    # At a corner count four shared edges and one object. Else count one
    # shared edge and one object. A single pixel across a seam is sufficient.
    left, top = np.moveaxis((xy-3)//16, -1, 0)
    right, bottom = np.moveaxis((xy+3)//16, -1, 0)
    tl, tr = 4*top + left, 4*top + right
    bl, br = 4*bottom + left, 4*bottom + right
    horizontal, vertical = left != right, top != bottom
    both = horizontal & vertical
    edges = np.stack((16*tl+tr, 16*tl+bl, 16*bl+br, 16*tr+br), -1)
    full = visible == 1
    use = full[..., None] & np.stack((horizontal, vertical, both, both), -1)
    shape = (*full.shape[:-1], 12)
    masks = dict(near_pair=near, far_pair=valid & ~near, near16=close, far16=targets(valid) & ~close,
                 split_edge=use.reshape(shape), split_object=full & (horizontal | vertical))
    return Cases(centers, edges.reshape(shape), masks)


def counts(geometry):
    result = {k: v.sum((1, 2, 3)).tolist() for k, v in geometry.masks.items()}
    return {**result, **{name: result[key] for key, name in COMPONENT.items()}}


@torch.inference_mode()
def inputs(idx):
    """Recompute actual graph components from images alone, independent of expert choices."""
    xy, visibility, rows = [], [], []
    for rec in T.RECORDINGS:
        row = []
        for p in T.UNSEEN:
            exam = T.W.exam(rec, p)
            e, s = exam.regular()
            if p == T.UNSEEN[0]:
                times = (e[:, None], s[:, None]+np.arange(-20, 1, 4))
                xy.append(exam.xy[times])
                visibility.append(exam.visible[times])
            obs = exam.frames[e[:, None], s[:, None]+np.arange(-23, 1)]
            row.append(coop_model.components(torch.from_numpy(obs)).numpy())
        rows.append(row)
    graph = np.asarray(rows)
    if (graph.shape != (4, 3, 128, 6, 16, 16) or graph.dtype != np.bool_
            or not graph.diagonal(axis1=-2, axis2=-1).all()
            or not np.array_equal(graph, graph.swapaxes(-2, -1))
            or not np.array_equal(graph, graph @ graph)):
        raise ValueError("Invalid connected components")
    return cases(np.stack(xy), np.stack(visibility), idx), graph


def agreement(relation, geometry):
    """Use the same geometry for graph membership and for pair equality."""
    flat = relation.reshape(*relation.shape[:-2], 256)
    same = np.take_along_axis(flat, geometry.centers[:, None], axis=-1)
    edges = np.take_along_axis(flat, geometry.edges[:, None], axis=-1)
    masks = geometry.masks
    # Unused edges include self comparisons and duplicate edges. Mask them
    # explicitly so each split object gets exactly one all-parts reading.
    all_parts = (edges | ~masks["split_edge"][:, None]).reshape(*edges.shape[:-1], 3, 4).all(-1)
    return dict(near_pair=T.rate(same, masks["near_pair"]), far_pair=T.rate(same, masks["far_pair"]),
                split_edge=T.rate(edges, masks["split_edge"]), split_object=T.rate(all_parts, masks["split_object"]))


def choices(paths):
    """Return a Boolean tile-by-tile matrix of exact unordered pair equality."""
    if paths.shape != (4, 6, 128, 8, 16, 2):
        raise ValueError("Invalid archive route shape")
    observed = paths[:, T.UNSEEN, :, :6]
    tiles = np.broadcast_to(np.arange(16), (4, 128, 6, 16))
    pairs = T.selections(observed, tiles)
    return pairs[..., :, None] == pairs[..., None, :]


def read(path, arm, geometry, graph, components):
    with np.load(path, allow_pickle=False) as data:
        hits = np.take(data["hit"][:, :, :, 1], T.UNSEEN, axis=1)
        result = {k: T.rate(hits[:, :, :, None], geometry.masks[k]) for k in ("near16", "far16")}
        if arm != "Dense":
            same = choices(data["paths"])
            result.update(agreement(same, geometry))
            if arm == "Coop":
                if (graph & ~same).any():
                    raise ValueError(f"Different choices within a component at {path}")
                result.update(components)
    return result


def analyze(out, previous, motion):
    torch.set_num_threads(2)
    idx = T.index()
    masks = T.subsets(idx)
    geometry, graph = inputs(idx)
    components = {COMPONENT[k]: v for k, v in agreement(graph, geometry).items()}
    common = dict(recordings=T.RECORDINGS, assignments=T.UNSEEN, saves=T.SAVES)
    tracking = dict(**common, counts=T.counts(masks), runs={})
    cooperation = dict(**common, counts=counts(geometry), runs={})
    for key in geometry.masks:
        print(key, "cases per recording", cooperation["counts"][key])
    print("Coop same-component percentages", {k: round(100*v, 2) for k, v in components.items()})
    print("Percent. Adjusted crossing, +16 crossing, near/far pairs, split edges and objects, +16 near/far.")
    for seed in (1, 2):
        for arm, base in (("Dense", previous), ("Fixed", previous), ("Persist", motion), ("Coop", out)):
            name = f"{arm}_s{seed}"
            folder = base / name
            routes = T.summarize(folder, arm != "Dense", idx, masks)
            tracking["runs"][name] = routes
            rows = {str(t): read(folder / f"forecast_{t}.npz", arm, geometry, graph, components)
                    for t in T.SAVES}
            mean = {k: float(np.mean([row[k] for row in rows.values()])) for k in rows[str(T.SAVES[0])]}
            cooperation["runs"][name] = dict(mean=mean, by_save=rows)
            crossing = routes["mean"]
            adj = crossing["pooled4"]["cross"]["adjusted"] if arm != "Dense" else None
            values = [adj, crossing["last4"]["cross"]["accuracy16"]]
            values.extend(mean.get(k) for k in (*COMPONENT, "near16", "far16"))
            print(f"{name:12}", " ".join(f"{100*v:6.2f}" if v is not None else "     -" for v in values))
    for key, record in (("tracking", tracking), ("cooperation", cooperation)):
        (out / f"{key}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    analyze(**vars(parser.parse_args()))
