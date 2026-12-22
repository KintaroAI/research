"""Task 00352. Test relative admission on earlier rejected E and old visual queries."""
import argparse
import json
from pathlib import Path

import numpy as np

from absence_inputs import KEYS, verify
from bound_diagnostic import LETTER
from buffer_train import KEYS as EXTRA
from competition_inputs import LENGTH, SELECTION
from folio_eval import archive
from priming_audit import require
import radiusread_eval as previous
import veto_route as R
from veto_train import writers


def exception(scores, special):
    """Rows are observations. Columns include every occupied key, even familiar rivals."""
    if scores.shape[1] < 2:
        return np.zeros(len(scores), bool)
    top = scores.argmax(1)
    best = scores.max(1)
    runner = np.partition(scores, -2, axis=1)[:, -2]
    return special[top] & (best >= .50) & (best >= 2*runner)


def changed(sums, counts, high, mapping, queries):
    """Compare the same archived states, without feeding any decision back."""
    original = previous.fallback(sums, counts, high, mapping, queries)
    used = counts > 0
    if used.sum() < 2:
        return np.zeros(len(queries), bool)
    centers = sums[used]
    scores = (queries @ centers.T)/np.linalg.norm(centers, axis=1)
    nearest = mapping[used][scores.argmax(1)]
    grant = exception(scores, 2*high[used] > counts[used])
    return grant & (nearest != original)


def visual(fresh, interleave, parent):
    with np.load(verify(parent/"keys.npz", KEYS)) as f:
        keys = {w: f[w] for w in ("A", "D", "Discs")}
    rows = {}
    for folder, arms in ((fresh, previous.DEVELOPMENT), (interleave, previous.TRANSFER)):
        keys["E"] = np.load(verify(folder/"letter_keys.npy", EXTRA))
        for arm in arms:
            with np.load(folder/arm/"selection.npz") as f:
                n = len(f["ticks"])
                states = [f[k] for k in ("sums", "counts", "high", "mapping")]
            require(all(len(v) == n for v in states), "Missing visual snapshots")
            by_world = {w: sum(int(changed(*s, x).sum()) for s in zip(*states, strict=True))
                        for w, x in keys.items()}
            rows[arm] = dict(ticks=n, total=n*sum(map(len, keys.values())),
                             changed=sum(by_world.values()), by_world=by_world)
    return rows


def static(scores, flags, special, bounds):
    """First apply compatibility, then allow a refused specialist to beat all rivals."""
    compatible = np.where(flags[:, None] == special, scores, -np.inf)
    best = compatible.max(1)
    floor = best >= .5
    accepted = best >= bounds[compatible.argmax(1)]
    rescued = ~accepted & flags & exception(scores, special)
    return np.stack((floor, accepted, accepted | rescued), axis=1)


def route(points, flags, opening, tolerance, relative):
    """Recompute the live proposal sequence. Accepted observations move the centers."""
    sums, counts, high, last = opening
    sums, counts, high = (a.copy() for a in (sums, counts, high))
    norm = np.linalg.norm(sums, axis=1)
    chosen = np.full(len(flags), R.REFUSE, np.uint8)
    for i, (x, flag) in enumerate(zip(points, flags, strict=True)):
        scores = (sums @ x)/norm
        special = 2*high > counts
        valid = np.where(special == flag, scores, -np.inf)
        j, sim = R.choose(valid, last)
        best = int(valid.argmax())
        if j != R.REFUSE and flag and counts[best] >= 32 and sim < norm[best]/counts[best]-tolerance:
            j = best if relative and exception(scores[None], special)[0] else R.REFUSE
        if j != R.REFUSE:
            sums[j] += x
            counts[j] += 1
            high[j] += flag
            norm[j] = np.linalg.norm(sums[j])
        chosen[i] = last = j
    return chosen


def contamination(letter, start, bound, cal):
    opening = R.opening(start)
    sums, counts, high, _ = opening
    special = 2*high > counts
    require(np.array_equal(special, [False, True, False]), "Expected D alone in high class")
    norm = np.linalg.norm(sums, axis=1)
    radius = np.where(special, np.maximum(.5, norm/counts), .5)
    current = np.where(special, np.maximum(.5, norm/counts-.05), .5)
    clips, flags = R.observed(letter, LETTER, R.threshold(cal), LENGTH)
    # All 47,969 pure E windows are compared against the same opening bank.
    # The first 6k chronological decisions also have an actual vm-00323 trace.
    length = 6000
    points = np.empty((length, sums.shape[1]), np.float64)
    scores = np.empty((LENGTH, len(sums)), np.float64)
    for i, x in R.batches(clips, LENGTH):
        scores[i:i+len(x)] = (x @ sums.T)/norm
        if i < length:
            points[i:i+len(x)] = x[:length-i]
    fixed, old, relative = static(scores[31:], flags[31:], special, radius).sum(0).tolist()
    _, now, revised = static(scores[31:], flags[31:], special, current).sum(0).tolist()
    prior = json.loads((bound/"diagnostic.json").read_text())["results"]["E"]
    require((LENGTH-31, fixed, old) == (prior["total"], prior["Fixed"]["accepted"],
                                      prior["Radius"]["accepted"]), "Original admissions differ")
    with np.load(verify(start/"Steady/selection.npz", SELECTION)) as s:
        prefix = s["chosen"][-31:]
    before = route(points, flags[:length], opening, 0., False)
    with np.load(bound/"Radius/selection.npz") as s, np.load(bound/"Radius/training.npz") as t:
        np.testing.assert_array_equal(before, s["chosen"], strict=True)
        np.testing.assert_array_equal(writers(before, prefix, 3), t["chosen"], strict=True)

    def affected(tolerance):
        after = route(points, flags[:length], opening, tolerance, True)
        return int((writers(after, prefix, 3)[31:] == 1).sum())

    return dict(total=LENGTH-31, Fixed=fixed, Radius=old, Relative=relative, rescued=relative-old,
                current=now, current_rescued=revised-now, live_total=length-31,
                writes=affected(0.), current_writes=affected(.05))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "fresh", "interleave", "parent", "letter", "start", "bound", "cal"):
        p.add_argument("--"+k, type=Path, required=True)
    a = p.parse_args()
    e = contamination(a.letter, a.start, a.bound, a.cal)
    rows = visual(a.fresh, a.interleave, a.parent)
    result = dict(E=e, visual=rows, passed=e["writes"] == e["current_writes"] == 0)
    a.out.mkdir(parents=True, exist_ok=True)
    archive(a.out/"safety.json", result, False)
    print(result, flush=True)
