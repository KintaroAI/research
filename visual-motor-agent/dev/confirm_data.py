"""Task 00287. Isolated contradictory outcomes on the hidden stream."""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path

import numpy as np

import hidden_data
from shift_data import tiles
import stream_data


ARMS = ("One", "Two")
CUTOFF = 6000
FLIPS = {"R":104, "N":221}
MARGIN = 8


def noise():
    """Return the training perturbations in chronological order, for assembly and scoring."""
    mask = np.zeros(sum(stream_data.COUNTS.values()), bool)
    rng = np.random.default_rng([287,1])
    for kind, count in FLIPS.items():
        possible = np.concatenate([
            np.arange(max(CUTOFF,v["start"])+MARGIN,v["stop"]-MARGIN,dtype=np.int64)
            for v in stream_data.schedule() if v["kind"] == kind])
        for i in rng.permutation(possible):
            if mask[i-MARGIN:i+MARGIN+1].any():
                continue
            mask[i] = True
            count -= 1
            if count == 0:
                break
        if count:
            raise ValueError("Insufficient separated examples")
    return mask


def test_noise():
    """One reversal per R and N block, indexed in the stored open-set order."""
    mask = np.zeros(len(hidden_data.order()), bool)
    rng = np.random.default_rng([287,2])
    for base in (3328,4864):
        i = base
        for _ in stream_data.GAPS:
            for pairs in hidden_data.BLOCKS:
                mask[rng.integers(i+MARGIN, i+2*pairs-MARGIN)] = True
                i += 2*pairs
    return mask


def opposite(images):
    """Swap all rendered m and n tiles using only this outcome."""
    cells = images.reshape(-1,4,16,4,16).transpose(0,1,3,2,4)
    m,n = tiles()[12:14]
    is_m, is_n = [(cells == glyph).all((-1,-2)) for glyph in (m,n)]
    if not np.all(is_m ^ is_n):
        raise ValueError("Expected only m and n")
    changed = np.where(is_m[...,None,None], n, m)
    return changed.transpose(0,1,3,2,4).reshape(images.shape)


def prepare(cache, vision, parent, source, previous, *, train_mask=None, test_mask=None):
    import torch
    import stream_cache

    torch.use_deterministic_algorithms(True)
    old = json.loads((previous/"manifest.json").read_text())["Hidden"]
    dest = np.argsort(stream_data.order())
    flip = noise() if train_mask is None else train_mask
    held_out = test_noise() if test_mask is None else test_mask
    truth = np.empty((len(flip),64,64), np.uint8)
    offset = 0

    def train(kind):
        nonlocal offset
        digest = hashlib.sha256()
        for x in hidden_data.train(kind,True):
            digest.update(x)
            ids = dest[offset:offset+len(x)]
            offset += len(x)
            truth[ids] = x[:, -2]
            chosen = flip[ids]
            if chosen.any():
                x = x.copy()
                x[chosen,-8:] = opposite(x[chosen,-8:])
            yield x
        if digest.hexdigest() != old["train_"+kind]["sha256"]:
            raise ValueError("Underlying stream changed")

    stream_cache.prepare(cache,vision,parent,source,train=train,
                         test=partial(hidden_data.test,hidden=True),references={"test_N":"test_R"})
    if offset != len(flip):
        raise ValueError("Training stream incomplete")
    torch.save(torch.from_numpy(truth),cache/"truth.pt")
    manifest = json.loads((cache/"manifest.json").read_text())
    for k in old:
        if (old[k] != manifest[k]) != (k in ("train_N","train_R")):
            raise ValueError("Unexpected change in data")
    manifest["flips"] = dict(train=np.flatnonzero(flip).tolist(),
                             test=np.flatnonzero(held_out).tolist())
    (cache/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("cache","vision","parent","source","previous"):
        parser.add_argument("--"+k,type=Path,required=True)
    prepare(**vars(parser.parse_args()))
