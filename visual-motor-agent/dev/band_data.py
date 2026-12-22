"""Task 00289. Render a weak peripheral cue, then split opening pixels into two streams."""
import argparse
from pathlib import Path

import numpy as np

from bursts_data import CUTOFF, noise, test_noise
import confirm_data
import hidden_data
from priming_eval import save
import stream_data


ARMS = ("Four", "Aligned", "Shuffled")
POLICIES = dict.fromkeys(ARMS, 4)


def kinds(test):
    if test:
        return np.repeat(stream_data.KINDS, [896,896,512,1024,1536,1536,1536])
    visits = stream_data.schedule()
    return np.repeat([v["kind"] for v in visits], [v["stop"]-v["start"] for v in visits])


def strips(test, *, seed=None):
    """All stimulus design, including shuffling, happens outside the controller."""
    labels = kinds(test)
    stream = 2 if test else 1
    rng = np.random.default_rng([289, stream] if seed is None else [291, seed, stream])
    chance = np.where(labels == "N", .75, np.where(labels == "R", .25, .5))
    right = rng.random(len(labels)) < chance
    pixels = rng.integers(22, 30, size=(len(labels),2,64), dtype=np.uint8)
    pixels[:, :, :32] += (16 * ~right[:, None, None]).astype(np.uint8)
    pixels[:, :, 32:] += (16 * right[:, None, None]).astype(np.uint8)
    pool = np.flatnonzero(np.isin(labels, ("R", "N")) &
                          (np.arange(len(labels)) >= (0 if test else CUTOFF)))
    shuffled = pixels.copy()
    shuffled[pool] = pixels[rng.permutation(pool)]
    return np.stack((pixels, pixels, shuffled))


def split(openings, bands):
    """Put a band on a blank edge. Restore the background for frozen vision."""
    if not (openings[:, -2:] == 22).all():
        raise ValueError("The peripheral channel would cover content")
    observed = openings.copy()
    observed[:, -2:] = bands
    edge = observed[:, -2:].copy()
    observed[:, -2:] = 22
    if not np.array_equal(observed, openings):
        raise ValueError("Content changed during visual separation")
    return edge


def observations(test):
    """Render training examples in source order, returning strips in presentation order."""
    raw = strips(test)
    result = np.empty_like(raw)
    dest = np.arange(raw.shape[1]) if test else np.argsort(stream_data.order())
    offset = 0
    for kind in (stream_data.KINDS if test else stream_data.COUNTS):
        source = hidden_data.test(kind,True) if test else hidden_data.train(kind,True)
        for sample in source:
            history = sample[0] if test else sample
            ids = dest[offset:offset+len(history)]
            offset += len(ids)
            # Discs fills the frame. Provide its independent fair strip beside the image.
            for j in range(len(ARMS)):
                band = raw[j,ids]
                result[j,ids] = band if kind == "Discs" else split(history[:,0], band)
    if offset != raw.shape[1] or not np.array_equal(result, raw):
        raise ValueError("Incomplete band stream")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("cache","vision","parent","source","previous"):
        parser.add_argument("--"+k,type=Path,required=True)
    args = parser.parse_args()
    bands = dict(live=observations(False), test=observations(True))
    confirm_data.prepare(**vars(args), train_mask=noise(), test_mask=test_noise())
    save(args.cache/"band.npz", bands)
