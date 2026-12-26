"""Task 471. Read the same Wan clips on a common 64×64 grid at three input sizes."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from folio_eval import archive
from priming_audit import require
from stream_live import save
from wanboard import check
import wanboard_scores
from wancursor import WARM
import wancursor_scores as reader

SIZES = (128, 192, 256)
PRIOR_SIZES = (128, 256)


def footprints(native, scale):
    """Split both spatial axes at the boundaries of the original pixels."""
    require(native.dtype == np.uint8 and native.shape[-2:] == (64*scale, 64*scale)
            and scale in (1, 2, 3, 4), "Expected 64, 128, 192 or 256 square byte images")
    return native.reshape(*native.shape[:-2], 64, scale, 64, scale)


def pool(native, scale):
    # Sums are exact. Division by 9 cannot yield a tie and stays at least 1/18 from it.
    # rint does one ties-to-even rounding after averaging the whole footprint.
    cells = footprints(native, scale)
    return np.rint(cells.mean(axis=(-3, -1), dtype=np.float32)).astype(np.uint8)


def reduce_images(native, clean, size):
    """Bound memory and measure native error against a replicated original."""
    require(size in (64, *SIZES) and native.shape == (*clean.shape[:2], size, size),
            "Wrong reconstruction shape")
    factor = size//64
    pooled = np.empty_like(clean)
    native_error = np.empty(clean.shape[:2], dtype=np.int64)
    for i in range(0, len(clean), 4):
        batch = slice(i, i+4)
        pooled[batch] = pool(native[batch], factor)
        cells = footprints(native[batch], factor)
        residual = np.subtract(cells, clean[batch, :, :, None, :, None], dtype=np.int16)
        np.abs(residual, out=residual)
        native_error[batch] = residual.sum(axis=(-4, -3, -2, -1), dtype=np.int64)
    return pooled, native_error


def add_native(stats, error, size, actions, overlap):
    tail = error[:, -8:]
    refresh = (actions[:, -8:] == 4).any(1)
    on = overlap[:, -8:]
    for name, part in (("all", error), ("tail", tail), ("refresh", tail[refresh]),
                       ("stable", tail[~refresh]), ("overlap", tail[on]), ("separate", tail[~on])):
        require(stats[name]["frames"] == part.size, "Unequal native and pooled sample counts")
        stats[name]["native_mae"] = int(part.sum())/(part.size*size*size) if part.size else None


def score(clean, actions, images):
    """Compute all comparisons from identical histories and the same original sprites."""
    require(clean.dtype == np.uint8 and clean.shape == (*actions.shape, 64, 64)
            and actions.dtype == np.int8 and ((0 <= actions) & (actions < 5)).all(), "Bad references")
    truth, _ = reader.read(clean, False)
    require((truth < 5).all(), "Unclear original tiles")
    overlap = (truth == 3).any(-1)
    arrays = dict(truth=truth, overlap=overlap)
    table, flags = {}, {}
    for size in sorted(images):
        key = str(size)
        pooled, native_error = reduce_images(images[size], clean, size)
        labels, peak, masks = reader.measure(pooled, truth, actions, False)
        arrays[key+"_pooled"] = pooled
        arrays[key+"_labels"], arrays[key+"_peak"] = labels, peak
        arrays.update({key+"_"+name: v for name, v in masks.items()})
        error = np.abs(pooled.astype(np.int16)-clean).sum((-1, -2))
        stats = table[key] = reader.counts(masks, error, actions, overlap)
        add_native(stats, native_error, size, actions, overlap)
        stats["latent_shape"] = [16, 9, size//8, size//8]
        stats["latent_values"] = int(np.prod(stats["latent_shape"]))
        stats["meets_target"] = 100*stats["tail"]["all_joint"] >= 99*stats["tail"]["clips"]
        flags[key] = masks
    table["paired"] = {a+"_"+b: reader.paired(flags[a], flags[b], overlap)
                       for a, b in combinations(flags, 2)}
    return arrays, table


def summarize(out, parent, size=None, previous=None):
    with np.load(check(parent/"Warm.npz", WARM), allow_pickle=False) as z:
        clean, actions, baseline = z["target"], z["actions"], z["Wan"]
        np.testing.assert_array_equal(clean, z["source"], strict=True)
    require(actions.shape == (180, 32), "Expected the vm446 primary sequences")
    images = {64: baseline}
    sizes = SIZES if previous is not None else PRIOR_SIZES
    for width in sizes if size is None else (size,):
        directory = previous if previous is not None and width in PRIOR_SIZES else out
        images[width] = np.load(directory/f"native_{width}.npy", mmap_mode="r", allow_pickle=False)
    arrays, table = score(clean, actions, images)
    reference = wanboard_scores.score(baseline, clean, actions)
    for group, values in reference.items():
        require(all(v == table["64"][group][k] for k, v in values.items()), "vm446 score mismatch")
    if size is not None:
        # Interim reads must not publish a partial comparison.
        print(json.dumps(table, allow_nan=False), flush=True)
        return
    save(out/"scores.npz", arrays)
    archive(out/"summary.json", table, False)
    for width in images:
        print(width, table[str(width)]["tail"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "parent"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--size", type=int, choices=SIZES)
    summarize(**vars(parser.parse_args()))
