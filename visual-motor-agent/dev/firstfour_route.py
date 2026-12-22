"""Task 00381. Shorten the first batch, keeping a full confirmation delay."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from absence_inputs import verify
from buffer_check import DISCARDED, LIVE, SKIP, STORED, spans
from decoy_route import readouts
from folio_eval import archive
from guard_route import BLOCK
from ratepair_train import verified
from repack_route import R, queries, require, save
from sevenback_inputs import LENGTH, TICKS, WORLDS
from sevenback_route import G_KEYS, IDLE, PRIOR, advance
from sevenback_visits import SLOTS, labels_by_time

ARM, FIRST = "First", 4
KEYS = np.array([0, 0, 2, 3, 1, 4, 5])


def confirmations(writes, prior, promoted):
    """Attribute by source time, including promotions straddling the archive join."""
    offset = len(prior)
    joined = np.r_[prior, writes]
    status = np.full(len(joined), SKIP, np.uint8)
    when = np.zeros(len(joined), np.int64)
    expected = np.zeros(len(writes), bool)
    for a, b, _ in spans(joined, IDLE):
        # The run already in progress at the join keeps its old boundaries.
        first = BLOCK if a < offset else FIRST
        status[a:b] = LIVE if b == len(joined) else DISCARDED
        left = a
        for end in range(a+first, b-BLOCK+1, BLOCK):
            tick = end+BLOCK-offset
            if tick > 0:
                expected[tick-1] = True
            when[left:end] = tick
            status[left:end] = STORED
            left = end
    np.testing.assert_array_equal(promoted, expected, strict=True)
    return status[offset:], when[offset:]


def gate(data, prior, stream):
    """The labels below are for rejection of an unsafe experiment only."""
    writes = data["writes"]
    status, when = confirmations(writes, prior, data["promoted"])
    kept = status == STORED
    np.testing.assert_array_equal(kept, data["incorporated"], strict=True)
    labels = stream["labels"]
    pure = labels_by_time(labels)
    correct = pure & (writes == np.array(SLOTS)[labels]) & (writes != IDLE)
    keyed = pure & (data["chosen"] == KEYS[labels])
    require(not (kept & ~(correct & keyed)).any(), "Unsafe weight or key confirmation")
    # The existing G run has 32 pending updates and 25 in progress. Its first
    # promotion confirms the old pending block and no new training examples.
    require(np.array_equal(np.flatnonzero(data["promoted"][:32]), [6])
            and not kept[:7].any() and (writes[:7] == 4).all(), "Broken inherited G promotion")
    counts = np.bincount(data["chosen"][kept], minlength=6)
    counts[5] += BLOCK
    np.testing.assert_array_equal(data["counts"][-1] - data["counts"][0], counts)
    short, start = [], 0
    for w, length in zip(stream["order"], stream["lengths"], strict=True):
        end = start + int(length)
        if length in (64, 96) and SLOTS[w] != IDLE:
            times = when[start:end]
            within = times[(times > 0) & (times <= end)]
            short.append(dict(world=WORLDS[w], length=int(length), by_exit=len(within),
                              first=int(within.min()-start) if len(within) else None,
                              retained=int((times > 0).sum())))
        start = end
    target = [r for r in short if r["length"] == 96]
    require(start == LENGTH and len(target) == 5 and all(r["by_exit"] >= FIRST for r in target),
            "Missed a 96-tick visit")
    return dict(short=short, stored=int(kept.sum()), mixed_writes=int(((writes < IDLE) & ~pure).sum()),
                mixed_stored=int((kept & ~pure).sum()), wrong_keys=int((kept & ~keyed).sum()),
                wrong_weights=int((kept & ~correct).sum()))


def route(out, seventh, sevenback, journey, parent, cal):
    clips = np.load(verified(sevenback, "clips.npy"), mmap_mode="r")
    loss = np.load(verified(sevenback, "loss.npy"))
    require(len(clips) == LENGTH+28 and loss.shape == (LENGTH, 2)
            and np.isfinite(loss).all(), "Invalid frozen observations")
    with np.load(verify(seventh/"Trade/selection.npz", PRIOR)) as old:
        prior = old["writes"]
        data = advance(clips, loss.sum(1) > R.threshold(cal), old, first_block=FIRST)
        cases, _ = readouts(journey, parent)
        cases["G"] = np.load(verify(seventh/"seventh_keys.npy", G_KEYS))
        queries(data, cases)
        for world in cases:
            name = world + "_route"
            np.testing.assert_array_equal(data[name][0], old[name][-1], strict=True)
    require(not data["split"].any() and (data["writes"] <= IDLE).all(), "Invalid decisions")
    np.testing.assert_array_equal(data["ticks"], TICKS)
    with np.load(verified(sevenback, "stream.npz")) as stream:
        result = gate(data, prior, stream)
    with np.load(verified(sevenback, "One/selection.npz")) as base:
        result["differences"] = {k:int((base[k] != data[k]).sum()) for k in ("writes", "chosen", "promoted")}
    path = out/ARM/"selection.npz"
    path.parent.mkdir(parents=True)
    save(path, data)
    result["selection_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    archive(out/"gate.json", result, False)
    print("Pre-training audit", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "seventh", "sevenback", "journey", "parent", "cal"):
        parser.add_argument("--"+key, type=Path, required=True)
    route(**vars(parser.parse_args()))
