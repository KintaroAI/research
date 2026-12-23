"""Task 00410. Carry only the local model assignment forward using observed block motion."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from folio_check import require
from patchvote_check import TICKS, SIZES, maps as routing, runner, expand, byte, equal
from tencontest_verify import histories

SOURCE = "149f6506aff5421bb86ee5ad8279fb0a70e0b1771c0809e9d80e50e7af3858dd"
WORLDS = ("A", "Discs", "Breakout")
METHODS = ("Whole", "Hard", "Drift")
HORIZON = {"A": 7, "Discs": 8, "Breakout": 8}
ORIGIN = 8*np.indices((8, 8)).reshape(2, -1).T


def verify(maps):
    manifest = (maps/"SHA256RESULT").read_bytes()
    require(hashlib.sha256(manifest).hexdigest() == SOURCE, "Unexpected vm-00393 source")
    hashes = {name: digest for digest, name in
              (line.split("  ", 1) for line in manifest.decode().splitlines())}
    for name in ["summary.json", *(f"pred/{t}_{w}.npz" for t in TICKS for w in WORLDS)]:
        with (maps/name).open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == hashes[name], "Changed "+name)
    return json.loads((maps/"summary.json").read_text())


def track(early, late):
    """Match each current tile against even coordinates in an earlier frame.

    Return integer row/column displacement in eight ticks and accepted reduction in SSE.
    Eight-bit dot products over 64 pixels and all intermediate sums are exact in float32.
    """
    n = len(early)
    require(early.shape == late.shape == (n, 64, 64) and early.dtype == late.dtype == np.uint8,
            "Expected two matched sets of grayscale inputs")
    candidates = np.indices((29, 29)).reshape(2, -1).T*2
    delta = ORIGIN[:, None]-candidates
    allowed = (np.abs(delta) <= 16).all(2)
    # Stable distance order breaks ties by the earlier frame's raster index.
    priority = np.where(allowed, (delta**2).sum(2), 1000)
    order = priority.argsort(axis=1, kind="stable")[:, :289]
    valid = np.take_along_axis(allowed, order, axis=1)
    offsets, gains = [], []
    for start in range(0, n, 32):
        old = np.lib.stride_tricks.sliding_window_view(early[start:start+32], (8, 8), axis=(1, 2))
        old = old[:, ::2, ::2].reshape(-1, 841, 64).astype(np.float32)
        now = late[start:start+32].reshape(-1, 8, 8, 8, 8).transpose(0, 1, 3, 2, 4)
        now = now.reshape(-1, 64, 64).astype(np.float32)
        cost = (now*now).sum(2)[:, :, None]+(old*old).sum(2)[:, None]
        cost -= 2*(now @ old.swapaxes(1, 2))
        ranked = np.take_along_axis(cost, order[None], 2)
        ranked[:, ~valid] = np.inf
        choice = ranked.argmin(2)
        best = np.take_along_axis(ranked, choice[:, :, None], 2)[:, :, 0].astype(np.int32)
        home = ranked[:, :, 0].astype(np.int32)
        gain = home-best
        move = (gain > 0) & (5*gain >= home)
        step = delta[np.arange(64), order[np.arange(64), choice]]
        offsets.append(np.where(move[..., None], step, 0).astype(np.int8))
        gains.append(np.where(move, gain, 0))
    return np.concatenate(offsets), np.concatenate(gains)


def project(step, gain, horizon):
    """Map each destination pixel to one source tile, keeping uncovered locations fixed."""
    n = len(step)
    require(step.shape == (n, 64, 2) and gain.shape == (n, 64) and horizon in (7, 8),
            "Bad motion geometry")
    owner = np.broadcast_to(expand(np.arange(64, dtype=np.uint8).reshape(1, 8, 8)), (n, 64, 64)).copy()
    covered = np.zeros_like(owner, bool)
    displacement = np.rint(step.astype(float)*horizon/8).astype(int)
    for i, confidence in enumerate(gain):
        # Write winners last, ties to smaller current raster index.
        for j in np.argsort(-confidence, kind="stable")[::-1]:
            if confidence[j] > 0:
                y, x = ORIGIN[j]+displacement[i, j]
                a, b = slice(max(y, 0), max(y+8, 0)), slice(max(x, 0), max(x+8, 0))
                owner[i, a, b] = j
                covered[i, a, b] = True
    return owner, covered


def read(maps, tick, w):
    with np.load(maps/"pred"/f"{tick}_{w}.npz", allow_pickle=False) as source:
        ids, hard, pair, whole, fixed = (source[k] for k in ("ids", "hard", "pair", "Whole", "Hard"))
        choices = routing(source["loss"], source["local"])
    equal(ids, choices["ids"], "global pair")
    equal(hard, choices["hard"], "original assignment")
    require(pair.shape == (SIZES[w], 2, 64, 64) and pair.dtype == np.float32
            and np.isfinite(pair).all(), "Bad pair")
    equal(whole, byte(pair[:, 0]), "Whole")
    equal(fixed, byte(np.where(expand(runner(ids, hard)), pair[:, 1], pair[:, 0])), "Hard")
    return ids, hard, pair, whole, fixed


def transport(ids, hard, pair, owner):
    """Only move the IDs. Always read each forecast at its original destination pixel."""
    choices = hard.reshape(len(ids), 64)[np.arange(len(ids))[:, None, None], owner]
    return choices, np.where(runner(ids, choices), pair[:, 1], pair[:, 0])


def run(out, maps):
    verify(maps)
    dest = out/"pred"
    dest.mkdir(parents=True, exist_ok=False)
    for w, history in histories():
        require(history.shape == (SIZES[w], 24, 64, 64), "Expected open histories")
        early, last = history[:, 15], history[:, 23]
        step, gain = track(early, last)
        owner, covered = project(step, gain, HORIZON[w])
        np.savez(dest/f"{w}.npz", step=step, gain=gain, owner=owner, covered=covered,
                 early=early, last=last, digest=hashlib.sha256(history.tobytes()).hexdigest())
        for tick in TICKS:
            ids, hard, pair, whole, fixed = read(maps, tick, w)
            choices, pixels = transport(ids, hard, pair, owner)
            np.savez(dest/f"{tick}_{w}.npz", ids=ids, hard=hard, moved=choices,
                     Whole=whole, Hard=fixed, Drift=byte(pixels))
        print(w, "matched and transported", len(history), "open histories at", len(TICKS), "saves")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "maps"):
        parser.add_argument("--"+name, type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    run(**vars(arguments()))
