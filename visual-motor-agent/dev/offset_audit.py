"""Task 00350. Count promotions under four snapshot timings on fixed writer traces."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from folio_eval import archive
from priming_audit import require


# Each row specifies the interval between promotion opportunities and the
# required age of the copy being promoted, in uninterrupted updates.
METHODS = {"Standard": (32, 32), "Half": (16, 16), "Offset8": (32, 24), "Offset16": (32, 16)}
WRITERS = {
    "Fixed": "ce387fa9a6916275462a28f950b79815604b04b89b79b6315ec6b29bd657a213",
    "Shuffled": "43dc929603c694bdcafd851456de4afcd35d6cb9f223f95d3c294a0dfdfa7930",
    "Jitter": "a6cb8538b2d839828bfff1ce71ad52f6b13d3cf56acc80b22df0617e43ec7210",
    "Loaded": "fe004ad0d833d95c403a049ea38a1ae8631f6aea638ebb31ac0d56bc69544515",
    "Empty": "5b582140cc14aee094a589caf8d529fc54680ba726c929934b32b767716c0baf",
    "Three": "83ad4011a76765245a82c5a0a30fda1b2698e97c7599bedb7e7dfa1f93597642",
}
LABELS = {
    "Fixed": "89c8f800df94546ab18f2b37ee9ddc9e699a768a557c2972662d041135adda67",
    "Shuffled": "966e82edf02216ce9957ecd886a8e2acf5e48aaecb908a54bae82a71166e797d",
    "Jitter": "638d18068b286658c906ceaafcbec6f4a7fd95062b02f0a11fdb1c98ab6ddcd1",
}


def spans(sequence):
    cuts = np.r_[0, 1+np.flatnonzero(sequence[1:] != sequence[:-1]), len(sequence)]
    return zip(cuts[:-1], cuts[1:], strict=True)


def kept(writes, method):
    """Mark original update ticks whose state has been promoted by the end."""
    require(writes.ndim == 1 and ((writes >= 0) & (writes <= 3)).all(), "Bad writer")
    period, lag = METHODS[method]
    result = np.zeros(len(writes), bool)
    for a, b in spans(writes):
        if writes[a] == 3:
            continue
        # Work in completed-update counts. A copy reaching maturity on the
        # final tick is permanent, with no forced promotion when a run ends.
        for t in range(a+period, b+1, period):
            result[a:t-lag] = True
    return result


def analyze(writes, labels, method, prior=None):
    require(labels.shape == writes.shape and len(labels) >= 32, "Misaligned labels")
    committed = kept(writes, method)
    if prior is None:
        require((writes[:31] == 3).all(), "Incomplete opening history")
        history = np.pad(labels, (31, 0), mode="edge")
    else:
        # vm328 Three follows 31 carried E frames. vm332 and vm333 start empty.
        history = np.pad(labels, (31, 0), constant_values=prior)
    mixed = np.ptp(np.lib.stride_tricks.sliding_window_view(history, 32), axis=1) > 0
    pure = committed & ~mixed
    short = [int(pure[a:b].sum()) for a, b in spans(labels) if b-a == 96]
    return dict(applied=int((writes < 3).sum()), committed=int(committed.sum()),
                pure=int(pure.sum()), mixed=int((committed & mixed).sum()),
                mixed_ticks=(np.flatnonzero(committed & mixed)+1).tolist(),
                slots=np.bincount(writes[committed], minlength=3).tolist(),
                short_totals=short, short_visits=int(np.count_nonzero(short)), short_pure=sum(short))


def checked(array, digest):
    require(array.dtype == np.uint8 and array.shape == (48000,) and
            hashlib.sha256(array.tobytes()).hexdigest() == digest, "Unexpected timing trace")
    return array


def audit(out, interleave, fresh, buffer, previous=None):
    # The older experiments refer to vm327's fixed recording. Also accept its
    # exact label sequence reconstructed from the published 12-round schedule.
    original = np.repeat(np.tile(np.arange(4, dtype=np.uint8), 12), 1000)
    if previous is not None:
        with np.load(previous/"stream.npz") as f:
            np.testing.assert_array_equal(f["labels"], original, strict=True)
    results = {}
    for name, digest in WRITERS.items():
        if name in LABELS:
            folder = interleave/name
            with np.load(folder/"stream.npz") as f:
                labels = checked(f["labels"], LABELS[name])
        else:
            folder = (buffer if name == "Three" else fresh)/name
            labels = checked(original, LABELS["Fixed"])
        with np.load(folder/"training.npz") as f:
            writes = checked(f["chosen"], digest)
        prior = 3 if name == "Three" else None
        rows = {m: analyze(writes, labels, m, prior) for m in METHODS}
        with np.load(folder/"slow_0.npz") as opening, np.load(folder/"slow_48000.npz") as end:
            np.testing.assert_array_equal(end["steps"]-opening["steps"], rows["Standard"]["slots"])
        results[name] = rows
        print(name, "committed, mixed, short visits, short updates",
              {m: (r["committed"], r["mixed"], r["short_visits"], r["short_pure"])
               for m, r in rows.items()}, flush=True)
    out.mkdir(parents=True, exist_ok=True)
    archive(out/"timing.json", dict(results=results), False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "interleave", "fresh", "buffer", "previous"):
        p.add_argument("--"+key, type=Path, required=key != "previous")
    audit(**vars(p.parse_args()))
