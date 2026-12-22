"""Task 00346. Summarize the surviving writer's observed inputs before return."""
import argparse
from pathlib import Path

import numpy as np

from absence_inputs import verify
from competition_inputs import CHECKPOINT
from folio_eval import archive
from priming_audit import require
from retire_calibration import BEGIN, END, TRAINING
from stream_live import save


CLIPS = "4e830d4b712cd8ee6c9b74bb655ae15fe7abf5b5422bc8f9ca5342f07f63cc39"
SURVIVOR = 2
PLANE = (64, 4, 4)


def noise(index):
    """One independently reproducible draw per eight applied survivor updates."""
    require(isinstance(index, (int, np.integer)) and index >= 0, "Invalid draw index")
    return np.random.default_rng([346, int(index)]).standard_normal((1, 6, *PLANE), dtype=np.float32)


def summarize(clips, written, begin):
    """Pool six observed planes per accepted window. No labels or targets."""
    require(written.ndim == 1 and 0 <= begin < len(written) and
            clips.shape == (len(written)+28, *PLANE) and clips.dtype == np.float32,
            "Unexpected recording layout")
    count = 0
    mean = np.zeros(PLANE, np.float64)
    m2 = np.zeros_like(mean)
    delta = 0.
    for t in range(begin, len(written)):
        if written[t] != SURVIVOR:
            continue
        # The 24 observed frames form six disjoint clips. Adjacent training
        # windows overlap, just as they do in the original learner.
        x = clips[t:t+24:4].astype(np.float64)
        delta += np.square(np.diff(x, axis=0)).sum()
        for plane in x:
            count += 1
            diff = plane-mean
            mean += diff/count
            m2 += diff*(plane-mean)
    require(count and np.isfinite(delta) and np.isfinite(mean).all() and
            np.isfinite(m2).all() and (m2 >= 0).all(), "Missing or invalid accepted histories")
    rms = np.sqrt(delta/((count//6)*5*mean.size))
    stats = dict(mean=mean.astype(np.float32), std=np.sqrt(m2/count).astype(np.float32),
                 count=np.int64(count))
    return stats, float(rms)


def collect(start, out):
    folder = start/"Steady"
    with np.load(verify(folder/"training.npz", TRAINING)) as f:
        written = f["chosen"]
    require(written.shape == (END,), "Unexpected previous lifetime")
    clips = np.load(verify(start/"clips.npy", CLIPS), mmap_mode="r")
    stats, rms = summarize(clips, written, BEGIN)
    with np.load(verify(folder/"240000.npz", CHECKPOINT)) as f:
        teacher = f["values"][SURVIVOR].copy()
    require(teacher.shape == (15808,) and teacher.dtype == np.float32 and
            np.isfinite(teacher).all(), "Bad teacher")
    out.mkdir(parents=True, exist_ok=True)
    save(out/"stats.npz", dict(**stats, teacher=teacher))
    # Diagnostic only. The generator reads stats.npz alone.
    archive(out/"calibration.json", dict(interplane_rms=rms), False)
    print("Planes", stats["count"], "inter-plane RMS", rms, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("start", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    collect(**vars(parser.parse_args()))
