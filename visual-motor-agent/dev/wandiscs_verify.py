"""Task 00473. Replay open disc trajectories and check every Wan readout on CPU."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from cursor_check import require
from ratecontrol_check import exact
from wanscale_verify import resample
from world.watch_world import WatchWorld


SEEDS = (1001, 3001, 3002, 3003)
SIDES = (64, 128, 192, 256)
KIND = ("food", "poison")
EACH = 45
FILMS = "fdc1042298b96f4127ee0491f357fc887fbf19e865f92503b0e6d6b6914000c3"
CHECKER = np.add.outer(np.arange(64)//2, np.arange(64)//2) % 2 == 0
FILES = {"config.json": "f0c1cc1d7decb5badc384f54691746a27a9aeff49f7ebca974e583389342d527",
         "diffusion_pytorch_model.safetensors": "d6e524b3fffede1787a74e81b30976dce5400c4439ba64222168e607ed19e793"}


def indices():
    """Take the midpoint of each equally spaced interval in each recording independently."""
    local = np.floor((np.arange(EACH)+.5)*256/EACH).astype(np.int64)
    return np.concatenate([local+256*i for i in range(len(SEEDS))])


def trajectories(seed, rows):
    """Advance the original physics directly. Retain just the specified s−24 through s+8."""
    require(seed in SEEDS and np.all((0 <= rows) & (rows < 256)), "Unexpected recording or row")
    copy, start = divmod(rows, 16)
    ticks = 200+125*start[:, None]+np.arange(-24, 9)
    world = WatchWorld(16, seed=seed)
    require(world.kind.tolist() == [0, 0, 1, 1] and world.renew == 0, "Unexpected world")
    positions = np.empty((ticks.max()+1, 16, 4, 2))
    dots = np.empty((len(positions), 16, 8, 2))
    for tick in range(len(positions)):
        if tick:
            world.pos = (world.pos+world.vel) % 64
            world._bounce()
            world.dot_pos = (world.dot_pos+world.dot_vel) % 64
        positions[tick] = world.pos
        dots[tick] = world.dot_pos
    return (positions[ticks, copy[:, None]], world.rad[copy], dots[ticks, copy[:, None]],
            world.dot_val[copy])


def raster(centers, radii, dots, intensities):
    """Independent toroidal drawing with a stationary checker and clipped background dots."""
    shape = centers.shape[:2]
    background = np.full((*shape, 64, 64), 21, np.uint8)
    dx, dy = np.moveaxis(np.floor(dots).astype(int).clip(0, 62), -1, 0)
    clip, step = np.indices(shape)
    values = np.rint(intensities).astype(np.uint8)
    for i in range(values.shape[1]):
        for y in (0, 1):
            for x in (0, 1):
                background[clip, step, dy[..., i]+y, dx[..., i]+x] = values[:, None, i]
    pixels = np.arange(64)+.5
    masks = []
    for j in range(4):
        delta = np.abs(centers[:, :, j, :, None]-pixels)
        distance = np.minimum(delta, 64-delta)**2
        masks.append(distance[..., 0, None, :]+distance[..., 1, :, None] <= radii[:, None, j, None, None]**2)
    marked = masks[0] | masks[1] | (CHECKER & (masks[2] | masks[3]))
    film = np.where(marked, np.uint8(94), background)
    return film, np.stack([m[:, -8:] for m in masks], 2), background[:, -8:].copy()


def source(out):
    wanted = indices()
    with np.load(out/"source.npz", allow_pickle=False) as data:
        exact(data["indices"], wanted, "regular starts")
        frames = data["frames"]
    masks, backgrounds = [], []
    for i, seed in enumerate(SEEDS):
        part = slice(EACH*i, EACH*(i+1))
        film, inside, dots = raster(*trajectories(seed, wanted[part] % 256))
        exact(frames[part], film, f"seed {seed} full films")
        masks.append(inside)
        backgrounds.append(dots)
    require(frames.shape == (180, 33, 64, 64), "Wrong film count, timing or dimensions")
    info = json.loads((out/"run.json").read_text())
    require(hashlib.sha256(frames).hexdigest() == FILMS, "Unexpected source pixels")
    expected = dict(revision="0fad780a534b6463e45facd96134c9f345acfa5b", files=FILES,
                    warm=FILMS, indices=hashlib.sha256(wanted).hexdigest(),
                    params=126892531, precision="float32", sampling="posterior mean",
                    scaling="integer pixel replication")
    require(all(info[k] == v for k, v in expected.items()), "Changed settings or input hashes")
    return frames, np.concatenate(masks), np.concatenate(backgrounds)


def native(out, frames, side):
    path = out/f"native_{side}.npy"
    info = json.loads((out/f"run_{side}.json").read_text())
    with path.open("rb") as file:
        require(hashlib.file_digest(file, "sha256").hexdigest() == info["sha256"], f"Native hash {side}")
    restored = np.load(path, mmap_mode="r", allow_pickle=False)
    digest, pixels, _ = resample(restored, frames, side)
    expected = dict(inputs=digest, count=180, batch=1, size=side, latent_shape=[16, 9, side//8, side//8],
                    weights_bytes=126892531*4)
    require(all(info[k] == v for k, v in expected.items()), f"Wrong inputs or dimensions {side}")
    require(np.isfinite(info["seconds"]) and info["seconds"] > 0
            and info["reserved_bytes"] >= info["peak_bytes"] >= info["weights_bytes"] > 0,
            f"Invalid timing or memory {side}")
    sample = info["process_mib"]
    require(sample is None or (type(sample) is int and sample > 0), f"Invalid process sample {side}")
    return pixels


def edges(images):
    """At each pixel count incident edges and add +1 per darker or −1 per lighter neighbor."""
    degree = np.zeros(images.shape, np.int8)
    weight = np.zeros_like(degree)
    for axis in (-1, -2):
        x, d, w = (v.swapaxes(-1, axis) for v in (images, degree, weight))
        delta = np.subtract(x[..., :-1], x[..., 1:], dtype=np.int16)
        boundary = np.abs(delta) >= 32
        sign = np.sign(delta).astype(np.int8)*boundary
        d[..., :-1] += boundary
        d[..., 1:] += boundary
        w[..., :-1] += sign
        w[..., 1:] -= sign
    return degree, weight


def errors(reference, images, degree, weight, copy=False):
    """Use signed endpoint weights for contrast and unsigned multiplicities for edge SSE."""
    def total(z):
        return z.sum(axis=(-1, -2), dtype=np.int64)

    def part(x, y, count, orientation):
        residual = np.subtract(x, y, dtype=np.int32)
        sq = residual*residual
        delta = np.diff(x.astype(np.int32), axis=1)
        if not copy:
            delta -= np.diff(y.astype(np.int32), axis=1)
        return dict(pairs=total(count)//2, contrast=total(orientation*x.astype(np.int16)),
                    aligned=total(orientation*y.astype(np.int16)), edge_sse=total(sq*count),
                    sae=total(np.abs(residual)), sse=total(sq),
                    motion_sae=total(np.abs(delta)), motion_sse=total(delta*delta))

    chunks = [part(*(a[i:i+6] for a in (reference, images, degree, weight)))
              for i in range(0, len(images), 6)]
    return {key: np.concatenate([x[key] for x in chunks]) for key in chunks[0]}


# Equal gains favor smaller squared distance, then dy, then dx.
SHIFTS = np.array(sorted(((x, y) for y in range(-8, 9) for x in range(-8, 9)),
                         key=lambda xy: xy[0]**2+xy[1]**2), dtype=np.int8)


def search(gain, inside):
    """Integrate each disc as one periodic interval per occupied row, using exact integer sums."""
    starts = inside & ~np.roll(inside, 1, -1)
    lengths = inside.sum(-1)
    require(np.array_equal(starts.sum(-1), lengths > 0), "Expected one wrapped interval per row")
    height = int((lengths > 0).sum(1).max())
    require(height > 0, "Empty disc")
    sample = np.arange(len(gain))[:, None, None]
    rows = np.argsort(lengths, axis=1)[:, -height:, None]
    widths = lengths[sample, rows]
    x = (starts.argmax(-1)[sample, rows]+SHIFTS[:, 0]) % 64
    y = (rows+SHIFTS[:, 1]) % 64
    prefix = np.zeros((*gain.shape[:2], 129), dtype=np.int32)
    np.cumsum(np.concatenate((gain, gain), axis=-1), axis=-1, dtype=np.int32, out=prefix[..., 1:])
    sums = (prefix[sample, y, x+widths]-prefix[sample, y, x]).sum(axis=1)
    return SHIFTS[sums.argmax(-1)], sums.max(-1) > 0


def locate(visible, reference, masks, dots):
    """Fit four discs independently, measuring improvement over the true scene without each."""
    shape = masks.shape[:-2]
    offsets = np.empty((*shape, 2), np.int8)
    found = np.empty(shape, bool)
    for slot in range(4):
        allowed = CHECKER if slot >= 2 else True
        for i in range(0, len(reference), 6):
            part = slice(i, i+6)
            area = masks[part, :, slot]
            blank = np.where(area & allowed, dots[part], reference[part])
            target = visible[part].astype(np.int16)
            gain = (np.abs(target-blank)-np.abs(target-94))*allowed
            moves, positive = search(gain.reshape(-1, 64, 64), area.reshape(-1, 64, 64))
            offsets[part, :, slot] = moves.reshape(*area.shape[:2], 2)
            found[part, :, slot] = positive.reshape(area.shape[:2])
    return offsets, found


def objects(shifts, found):
    """Every disc persists and stays visible on the torus, including across the seam."""
    distance = np.hypot(*np.moveaxis(shifts.astype(float), -1, 0))
    centered, held = found & (distance == 0), found & (distance <= 2)
    stats = dict(all_exact=int(centered.all((1, 2)).sum()), all_held=int(held.all((1, 2)).sum()))
    for k, name in enumerate(KIND):
        take = slice(2*k, 2*k+2)
        eligible = found[..., take].size
        good = int(held[..., take].sum())
        exact_count = int(centered[..., take].sum())
        far = int((found[..., take] & ~held[..., take]).sum())
        lost = int((~found[..., take]).sum())
        stats[name] = dict(n=eligible, hits=good, exact=exact_count, far=far, misses=lost,
                           held=good/eligible, centered=exact_count/eligible, lost=lost/eligible)
    return stats


def summary(errors, shifts, found, side):
    def group(take):
        rows = {}
        for name, start, first in (("all", 0, 0), ("tail", 24, 23)):
            values = {k: int(v[take, first if k.startswith("motion_") else start:].sum())
                      for k, v in errors.items()}
            frames = len(found[take])*(32-start)
            transitions = len(found[take])*(31-first)
            pixels, change = frames*4096, transitions*4096
            edge = 2*values["pairs"]
            rows[name] = dict(**values, frames=frames, pixels=pixels, transitions=transitions,
                              motion_pixels=change, edge_pixels=edge, mae=values["sae"]/pixels,
                              rmse=math.sqrt(values["sse"]/pixels),
                              edge_rmse=math.sqrt(values["edge_sse"]/edge),
                              contrast_pct=100*values["aligned"]/values["contrast"],
                              motion_mae=values["motion_sae"]/change,
                              motion_rmse=math.sqrt(values["motion_sse"]/change))
        rows["tail"].update(objects(shifts[take], found[take]))
        return rows

    records = {str(seed): group(slice(i*EACH, (i+1)*EACH)) for i, seed in enumerate(SEEDS)}
    macro = {}
    for scope in ("all", "tail"):
        values = [r[scope] for r in records.values()]
        macro[scope] = {k: math.fsum(v[k] for v in values)/len(values)
                        for k, x in values[0].items() if isinstance(x, float)}
    for name in KIND:
        macro["tail"][name] = {k: math.fsum(v["tail"][name][k] for v in records.values())/len(records)
                               for k in ("held", "centered", "lost")}
    return dict(**group(slice(None)), recordings=records, macro=macro,
                latent_shape=[16, 9, side//8, side//8] if side else None,
                latent_values=16*9*(side//8)**2 if side else None)


def verify(out):
    frames, masks, dots = source(out)
    reference = frames[:, 1:]
    degree, weight = edges(reference)
    table = json.loads((out/"summary.json").read_text())
    cases = ["clean", "copy", *map(str, SIDES)]
    require(set(table) == set(cases), "Wrong cases")
    with np.load(out/"scores.npz", allow_pickle=False) as saved:
        exact(saved["eligible"], np.ones((180, 8, 4), bool), "eligible discs")
        checked = {"eligible"}
        for key in cases:
            side = int(key) if key.isdigit() else None
            if side:
                pixels = native(out, frames, side)
            else:
                pixels = reference if key == "clean" else frames[:, :-1]
            metrics = errors(reference, pixels, degree, weight, copy=key == "copy")
            shifts, found = locate(pixels[:, -8:], reference[:, -8:], masks, dots)
            for metric, value in dict(pooled=pixels, shifts=shifts, found=found, **metrics).items():
                name = metric if metric in ("pairs", "contrast") else key+"_"+metric
                exact(saved[name], value, name)
                checked.add(name)
            totals = summary(metrics, shifts, found, side)
            require(totals == table[key], "Incorrect pooled, recording or macro statistics for "+key)
            print(key, "verified all frames and shifts. Final eight", totals["tail"], flush=True)
        require(set(saved.files) == checked, "Unexpected score fields")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    verify(**vars(parser.parse_args()))
