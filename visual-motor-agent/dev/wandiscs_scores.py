"""Task 473. Matched reconstruction, motion and object scores on four open Discs films."""
import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import fmean

import numpy as np

import cross_discs as discs
from folio_eval import archive
from priming_audit import require
from stream_live import save
import wm_measures as wm

SIZES = (64, 128, 192, 256)
ROWS = 45
TAIL = 8
SPATIAL = ("sae", "sse", "pairs", "edge_sse", "contrast", "aligned")
TEMPORAL = ("motion_sae", "motion_sse")
RATES = ("mae", "rmse", "edge_rmse", "contrast_pct", "motion_mae", "motion_rmse")


def pool(native, size):
    """Average complete, aligned footprints once. A half rounds to the even byte."""
    require(size in SIZES and native.dtype == np.uint8 and native.ndim == 4
            and native.shape[-2:] == (size, size), "Unexpected native reconstruction")
    if size == 64:
        return np.array(native)
    factor = size//64
    area = factor**2
    output = np.empty((*native.shape[:2], 64, 64), np.uint8)
    for i in range(0, len(native), 4):
        batch = native[i:i+4]
        samples = batch.reshape(*batch.shape[:2], 64, factor, 64, factor)
        total = samples.sum(axis=(-3, -1), dtype=np.uint16)
        q, r = np.divmod(total, area)
        output[i:i+4] = q+((2*r > area) | ((2*r == area) & (q % 2 == 1)))
    return output


def image_errors(reference, images, stationary=False):
    """vm221 edge endpoints, oriented contrasts, image and temporal-difference errors.

    Copy predicts the last true image anew for each step, so its estimated
    change is zero. The other cases compare two consecutive decoded frames.
    """
    require(reference.shape == images.shape and reference.ndim == 4 and
            reference.dtype == images.dtype == np.uint8, "Expected matching byte films")
    n, t = images.shape[:2]
    out = {k: np.zeros((n, t), np.int64) for k in SPATIAL}
    out.update({k: np.empty((n, t-1), np.int64) for k in TEMPORAL})
    for j in range(0, n, 8):
        take = slice(j, j+8)
        x, y = reference[take].astype(np.int32), images[take].astype(np.int32)
        delta = y-x
        sq = delta**2
        out["sae"][take] = np.abs(delta).sum((-2, -1))
        out["sse"][take] = sq.sum((-2, -1))
        for axis in (-2, -1):
            original = np.diff(x, axis=axis)
            valid = np.abs(original) >= 32
            measured = np.diff(y, axis=axis)
            pixels = np.moveaxis(sq, axis, -1)
            endpoints = pixels[..., :-1]+pixels[..., 1:]
            out["pairs"][take] += valid.sum((-2, -1))
            out["edge_sse"][take] += (np.moveaxis(valid, axis, -1)*endpoints).sum((-2, -1))
            out["aligned"][take] += (valid*np.sign(original)*measured).sum((-2, -1))
            out["contrast"][take] += (valid*np.abs(original)).sum((-2, -1))
        motion = -np.diff(x, axis=1) if stationary else np.diff(delta, axis=1)
        out["motion_sae"][take] = np.abs(motion).sum((-2, -1))
        out["motion_sse"][take] = (motion**2).sum((-2, -1))
    return out


def locations(frames, indices, cases):
    """Use the project reader on s+1 through s+8, with a fixed object order.

    Keep raw best shifts even for misses. A shift earns credit only when the
    object was eligible and its best gain was strictly positive.
    """
    n = len(indices)
    eligible = np.empty((n, TAIL, 4), bool)
    for row in cases.values():
        row["shifts"] = np.empty((*eligible.shape, 2), np.int8)
        row["found"] = np.empty_like(eligible)
    block, local = np.divmod(indices, discs.PER_RECORDING)
    require(((0 <= block) & (block < len(discs.OPEN))).all(), "Expected open recording indices")
    for i, seed in enumerate(discs.OPEN):
        take = np.flatnonzero(block == i)
        if not len(take):
            continue
        exam, e, s = discs._recording(seed)
        e, s = e[local[take]], s[local[take]]
        source = exam.frames[e[:, None], s[:, None]+np.arange(-24, 9)]
        np.testing.assert_array_equal(frames[take], source, strict=True)
        ticks = s[:, None]+np.arange(1, TAIL+1)
        things = exam.things(np.repeat(e, TAIL), ticks.ravel())
        targets = [th for kind in discs.KINDS for th in things if th["kind"] == kind]
        require([th["kind"] for th in targets] == ["food", "food", "poison", "poison"],
                "Expected two discs of each kind")
        for slot, th in enumerate(targets):
            eligible[take, :, slot] = th["ok"].reshape(-1, TAIL)
            for row in cases.values():
                tail = row["pooled"][take, -TAIL:].reshape(-1, 64, 64)
                shift, gain = wm.locate(tail, th)
                row["shifts"][take, :, slot] = shift.reshape(-1, TAIL, 2)
                row["found"][take, :, slot] = (th["ok"] & (gain > 0)).reshape(-1, TAIL)
    return eligible


def visibility(shifts, found, eligible):
    require(wm.HOLD == 2 and shifts.shape == (*found.shape, 2) and found.shape == eligible.shape,
            "Discs hold criterion or dimensions changed")
    radius2 = (shifts.astype(np.int32)**2).sum(-1)
    exact = eligible & found & (radius2 == 0)
    held = eligible & found & (radius2 <= wm.HOLD**2)
    visible = eligible.any(axis=(1, 2))
    result = dict(all_held=int((visible & (held | ~eligible).all((1, 2))).sum()),
                  all_exact=int((visible & (exact | ~eligible).all((1, 2))).sum()))
    for name, slots in (("food", slice(0, 2)), ("poison", slice(2, 4))):
        n = int(eligible[..., slots].sum())
        require(n > 0, "Recording has no eligible "+name)
        hits = int(held[..., slots].sum())
        same = int(exact[..., slots].sum())
        missed = int((eligible[..., slots] & ~found[..., slots]).sum())
        result[name] = dict(n=n, hits=hits, exact=same, misses=missed, far=n-hits-missed,
                            held=hits/n, centered=same/n, lost=missed/n)
    return result


def errors(row, take, tail):
    """For the final eight frames include the change from s to s+1."""
    span = slice(-TAIL, None) if tail else slice(None)
    numbers = {k: int(row[k][take, span].sum()) for k in (*SPATIAL, *TEMPORAL)}
    frames = row["sse"][take, span].size
    transitions = row["motion_sse"][take, span].size
    pixels, motion_pixels = frames*4096, transitions*4096
    edge_pixels = 2*numbers["pairs"]
    require(edge_pixels > 0 and motion_pixels > 0, "Need reference edges and transitions")
    numbers.update(frames=frames, pixels=pixels, transitions=transitions, motion_pixels=motion_pixels,
                   edge_pixels=edge_pixels, mae=numbers["sae"]/pixels, rmse=sqrt(numbers["sse"]/pixels),
                   edge_rmse=sqrt(numbers["edge_sse"]/edge_pixels),
                   contrast_pct=100*numbers["aligned"]/numbers["contrast"],
                   motion_mae=numbers["motion_sae"]/motion_pixels,
                   motion_rmse=sqrt(numbers["motion_sse"]/motion_pixels))
    return numbers


def summarize(row, eligible, indices, size):
    def group(take):
        tail = errors(row, take, True)
        tail.update(visibility(row["shifts"][take], row["found"][take], eligible[take]))
        return dict(all=errors(row, take, False), tail=tail)

    totals = group(slice(None))
    records = {str(seed): group(indices//discs.PER_RECORDING == j) for j, seed in enumerate(discs.OPEN)}
    macro = {scope: {k: fmean(entry[scope][k] for entry in records.values()) for k in RATES}
             for scope in ("tail", "all")}
    for kind in discs.KINDS:
        macro["tail"][kind] = {k: fmean(entry["tail"][kind][k] for entry in records.values())
                               for k in ("held", "centered", "lost")}
    shape = [16, 9, size//8, size//8] if size else None
    return dict(**totals, recordings=records, macro=macro, latent_shape=shape,
                latent_values=int(np.prod(shape)) if shape else None)


def score(frames, indices, native):
    rows = (np.arange(ROWS)*2+1)*discs.PER_RECORDING//(2*ROWS)
    expected = np.concatenate([rows+k*discs.PER_RECORDING for k in range(len(discs.OPEN))])
    np.testing.assert_array_equal(indices, expected.astype(np.int64), strict=True)
    require(frames.shape == (len(indices), 33, 64, 64) and frames.dtype == np.uint8, "Bad source")
    reference = frames[:, 1:]
    cases = dict(clean=dict(pooled=reference), copy=dict(pooled=frames[:, :-1]))
    for size, values in native.items():
        require(values.shape[:2] == reference.shape[:2], "Incomplete native sequence")
        cases[str(size)] = dict(pooled=pool(values, size))
    eligible = locations(frames, indices, cases)
    arrays, table = dict(eligible=eligible), {}
    for key, row in cases.items():
        row.update(image_errors(reference, row["pooled"], stationary=key == "copy"))
        table[key] = summarize(row, eligible, indices, int(key) if key.isdigit() else None)
        for name, values in row.items():
            field = name if name in ("pairs", "contrast") else key+"_"+name
            arrays[field] = values
    return arrays, table


def run(out, size=None):
    with np.load(out/"source.npz", allow_pickle=False) as z:
        frames, indices = z["frames"], z["indices"]
    widths = SIZES if size is None else (size,)
    native = {s: np.load(out/f"native_{s}.npy", mmap_mode="r", allow_pickle=False) for s in widths}
    arrays, table = score(frames, indices, native)
    if size is not None:
        print(json.dumps(table[str(size)], allow_nan=False), flush=True)
        return
    save(out/"scores.npz", arrays)
    archive(out/"summary.json", table, False)
    for key, record in table.items():
        print(key, record["tail"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", type=int, choices=SIZES)
    run(**vars(parser.parse_args()))
