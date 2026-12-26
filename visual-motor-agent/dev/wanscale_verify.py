"""Tasks 00471–00472. Rebuild Wan's inputs and independently audit each readout on CPU."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from cursor_check import array, require
import eight_verify as game
from ratecontrol_check import exact, manifest, verified
import wanboard_verify as baseline
import wancursor_verify as prior


N, STEPS = 180, 32
BATCHES = {64: 4, 128: 4, 192: 1, 256: 1}
PREVIOUS = "8354345ab6872e5327959788976b5b697f1bfb0eba5cc2e211774f59648fd97e"


def source(parent, out):
    """Check the pinned archive and re-render the anchor, moves, boards and command lights."""
    hashes = manifest(parent, prior.PARENT)
    data = game.load(verified(parent, hashes, "Warm.npz"))
    expected = json.loads(verified(parent, hashes, "summary.json").read_text())["Warm"]["Wan"]
    old = json.loads(verified(parent, hashes, "run.json").read_text())
    new = json.loads((out/"run.json").read_text())
    settings = dict(warm=hashes["Warm.npz"], revision=old["revision"], files=old["files"],
                    params=old["params"]["Wan"], precision="float32", sampling="posterior mean",
                    scaling="integer pixel replication")
    require(all(new[k] == v for k, v in settings.items()), "Changed Wan settings or input archive")
    require(old["timing_ms"]["Warm"]["Wan"]["codes"] == [16, 9, 8, 8], "Baseline code shape")
    actions = array(data["actions"], (N, STEPS), np.int8, "commands")
    frames = np.concatenate((data["anchor"][:, None], data["target"]), axis=1)
    array(frames, (N, STEPS+1, 64, 64), np.uint8, "original film")
    states = game.positions(frames)
    require((states >= 0).all(), "Unclear true state")
    exact(states[:, 24], game.starts()[:N], "warm starts")
    lights = np.concatenate([game.lights(N*t, seed, 4).reshape(N, t, 8, 8)
                             for t, seed in ((24, 46013), (8, 46014))], axis=1)
    anchor = game.feedback(states[:, 0])
    moves = game.practice(states, actions, lights)
    baseline.check_inputs(data, dict(anchor=anchor, actions=actions, source=moves, target=moves))
    c, g, b = states[:, 1:].transpose(2, 0, 1)
    ids = np.arange(36)
    labels = (ids == c[..., None]) + 2*(ids == g[..., None]) + 4*(ids == b[..., None])
    truth = labels.astype(np.uint8)
    exact(prior.read(frames[:, 1:], False)[0], truth, "clean cell types")
    return frames, actions, truth, data["Wan"], expected


def pool(images, scale):
    """Accumulate each subpixel offset separately and round the integer quotient to even."""
    require(scale in (1, 2, 3, 4) and images.shape[-2:] == (64*scale, 64*scale)
            and images.dtype == np.uint8, "Invalid native image")
    sums = np.zeros((*images.shape[:-2], 64, 64), dtype=np.uint16)
    for y in range(scale):
        for x in range(scale):
            sums += images[..., y::scale, x::scale]
    area = scale*scale
    whole, rest = np.divmod(sums, area)
    up = (2*rest > area) | ((2*rest == area) & (whole % 2 == 1))
    return (whole+up).astype(np.uint8)


def resample(native, frames, side):
    """Hash expanded inputs including anchors. Read outputs and native errors excluding anchors."""
    require(side in BATCHES, "Unknown scale")
    batch, count = frames.shape[:2]
    array(native, (batch, count-1, side, side), np.uint8, "native reconstruction")
    scale = side//64
    index = np.arange(side)//scale
    digest = hashlib.sha256()
    restored = np.empty((batch, count-1, 64, 64), np.uint8)
    error = np.empty((batch, count-1), np.int64)
    for i in range(0, batch, 4):
        part = slice(i, i+4)
        pixels = frames[part].take(index, axis=2).take(index, axis=3)
        digest.update(pixels)
        difference = np.subtract(native[part], pixels[:, 1:], dtype=np.int16)
        np.abs(difference, out=difference)
        error[part] = difference.sum(axis=(-1, -2))
        restored[part] = pool(native[part], scale)
    return digest.hexdigest(), restored, error


def native_readout(out, frames, side):
    info = json.loads((out/f"run_{side}.json").read_text())
    path = out/f"native_{side}.npy"
    baseline.check_file(path, info["sha256"])
    native = np.load(path, mmap_mode="r", allow_pickle=False)
    digest, pixels, error = resample(native, frames, side)
    expected = dict(inputs=digest, count=N, batch=BATCHES[side], size=side,
                    latent_shape=[16, 9, side//8, side//8])
    require(all(info[k] == v for k, v in expected.items()), f"Changed {side} inputs or settings")
    require(np.isfinite(info["seconds"]) and info["seconds"] > 0 and info["peak_bytes"] > 0,
            f"Bad {side} timing or memory")
    return pixels, error


def groups(actions, overlap):
    tail = np.zeros_like(actions, dtype=bool)
    tail[:, -8:] = True
    refresh = ((actions == 4) & tail).any(-1, keepdims=True)
    return dict(all=np.ones_like(tail), tail=tail, refresh=tail & refresh, stable=tail & ~refresh,
                overlap=tail & overlap, separate=tail & ~overlap)


def counts(flags, actions, use, error, native, side):
    row = baseline.counts(dict(error=error, **flags), actions)
    for name, take in use.items():
        n = int(take.sum())
        if name not in row:
            row[name] = dict(frames=n, mae=int(error[take].sum())/(4096*n) if n else None,
                             **{k: int(v[take].sum()) for k, v in flags.items()})
        require(row[name]["frames"] == n, "Different number of frames in "+name)
        row[name]["native_mae"] = int(native[take].sum())/(n*side*side) if n else None
    row["latent_shape"] = [16, 9, side//8, side//8]
    row["latent_values"] = 16*9*(side//8)**2
    row["meets_target"] = row["tail"]["all_joint"] >= (99*len(actions)+99)//100
    return row


def paired(first, second, use):
    rows = {}
    for name in ("all", "tail", "overlap", "separate"):
        take = use[name]
        rows[name] = {key: prior.paired(v[take], second[key][take]) for key, v in first.items()}
        if name in ("all", "tail"):
            rows[name]["all_joint"] = prior.paired(*[(~take | m["joint"]).all(-1) for m in (first, second)])
    return rows


def previous_scores(previous, out, saved):
    """Bind the reused native files, model settings and every old score to vm456."""
    hashes = manifest(previous, PREVIOUS)
    old = json.loads(verified(previous, hashes, "run.json").read_text())
    now = json.loads((out/"run.json").read_text())
    for field in ("warm", "files", "revision", "params", "precision", "sampling", "scaling"):
        require(now[field] == old[field], "Changed vm456 "+field)
    for size in (128, 256):
        # native_readout recomputes this hash when reading the pixels below.
        settings = json.loads(verified(previous, hashes, f"run_{size}.json").read_text())
        require(settings["sha256"] == hashes[f"native_{size}.npy"], f"Bad vm456 native hash {size}")
    with np.load(verified(previous, hashes, "scores.npz"), allow_pickle=False) as original:
        reuse(saved, original)
    return json.loads(verified(previous, hashes, "summary.json").read_text())


def reuse(saved, original):
    expected = {name for name in saved.files if not name.startswith("192_")}
    require(set(original.files) == expected, "Incorrect vm456 fields")
    for key in original.files:
        exact(saved[key], original[key], "vm456 "+key)


def verify(out, parent, previous=None):
    frames, actions, truth, original, expected = source(parent, out)
    overlap = (truth == 3).any(-1)
    use = groups(actions, overlap)
    table, masks = {}, {}
    with np.load(out/"scores.npz", allow_pickle=False) as saved:
        if previous is not None:
            old = previous_scores(previous, out, saved)
        exact(saved["truth"], truth, "real sprites")
        exact(saved["overlap"], overlap, "cursor on target")
        checked = {"truth", "overlap"}
        for side in (64, 128, 192, 256) if previous is not None else (64, 128, 256):
            key = str(side)
            folder = previous if previous is not None and side in (128, 256) else out
            pixels, native = (original, None) if side == 64 else native_readout(folder, frames, side)
            error = np.abs(pixels.astype(np.int16)-frames[:, 1:]).sum((-1, -2))
            fields = prior.results(pixels, truth, actions, False)
            for k, values in dict(pooled=pixels, **fields).items():
                name = key+"_"+k
                exact(saved[name], values, name)
                checked.add(name)
            flags = masks[key] = {k: v for k, v in fields.items() if v.dtype == bool}
            row = table[key] = counts(flags, actions, use, error, error if native is None else native, side)
            if side == 64:
                baseline.compare(expected, row, "vm446 Wan")
            print(side, "last eight", row["tail"], "on ring", row["overlap"], flush=True)
        require(set(saved.files) == checked, "Unexpected score fields")
    table["paired"] = {a+"_"+b: paired(masks[a], masks[b], use) for a, b in combinations(masks, 2)}
    require(json.loads((out/"summary.json").read_text()) == table, "Incorrect comparisons or counts")
    if previous is not None:
        reused = {k: table[k] for k in ("64", "128", "256")}
        reused["paired"] = {k: v for k, v in table["paired"].items() if "192" not in k.split("_")}
        require(old == reused, "Changed vm456 summary or paired counts")
        print("Matched vm456 archive, all reused arrays and prior comparisons.")
    print("Matched vm446, expanded inputs, native hashes, pooled bytes, cell and command scores, "
          "paired changes, errors and latent dimensions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--previous", type=Path, help="vm456 archive for the 192-pixel extension")
    verify(**vars(parser.parse_args()))
