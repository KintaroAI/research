"""Task 00336. Check provisional writes and retention after opening a fourth slot."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import absence_check as A
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import fourth_check as B
import selective_check as L
import vectors_check as V
import veto_check as Q


def append_private(initial, original, ids):
    """The spare inherits vm241's optimizer as well as its predictions."""
    values, moments, clocks = initial
    weights = original["weights"].detach().cpu().numpy()
    adam = original["moments"].detach().cpu().numpy()
    require(arm_shapes(values, moments, clocks, ids) and adam.shape == (2, len(weights))
            and original["updates"] == 900480, "Wrong inherited optimizer")
    return (np.concatenate((values, weights[ids][None])),
            np.concatenate((moments, adam[:, ids][None])),
            np.append(clocks, np.int64(original["updates"])))


def arm_shapes(values, moments, clocks, ids):
    return (values.shape == (len(clocks), len(ids)) and moments.shape == (len(clocks), 2, len(ids))
            and values.dtype == moments.dtype == np.float32 and clocks.dtype == np.int64)


def route(keys, flags, old, ticks=Q.SAVES):
    prior = old["counts"][-1]
    require((prior > 0).all() and ticks[0] == 0 and ticks[-1] == len(flags), "Invalid opening")
    spare = len(prior)
    sums = np.zeros((spare+1, old["sums"].shape[-1]), np.float64)
    counts, high = np.zeros((2, spare+1), np.int64)
    sums[:spare], counts[:spare], high[:spare] = old["sums"][-1], prior, old["high"][-1]
    snapshots = [(sums.copy(), counts.copy(), high.copy())]
    previous = int(old["chosen"][-1])
    requests, held = np.zeros((2, len(flags)), bool)
    chosen, similarity = np.empty(len(flags), np.uint8), np.empty(len(flags), np.float64)
    for i, (key, flag) in enumerate(zip(keys, flags, strict=True)):
        slot, similarity[i] = Q.admit(key, flag, sums, counts, high, previous)
        if slot == Q.REFUSE and counts[spare] == 0:
            slot = spare
            requests[i] = True
            # Check the complete request window instead of maintaining a counter.
            held[i] = i < 31 or not requests[i-31:i+1].all()
        chosen[i] = previous = slot
        if slot != Q.REFUSE and not held[i]:
            sums[slot] += key
            counts[slot] += 1
            high[slot] += flag
        if i+1 in ticks:
            snapshots.append((sums.copy(), counts.copy(), high.copy()))
    sums, counts, high = map(np.stack, zip(*snapshots, strict=True))
    require(np.array_equal(counts.sum(1)-counts[0].sum(),
                           [np.sum((chosen[:t] != Q.REFUSE) & ~held[:t]) for t in ticks]),
            "Wrong number of committed observations")
    return dict(ticks=np.array(ticks, np.int64), chosen=chosen, similarity=similarity, sums=sums,
                counts=counts, high=high, requests=requests, held=held)


def diagnostic(prior, old, threshold):
    """The static test concerns the three occupied opening slots, before any recruitment."""
    data = Q.arrays(prior, Q.PRIOR)
    labels = E.archived(prior/"stream.npz", L.STREAM)["labels"]
    flags = data["loss"][:-31].sum(1) > threshold
    keys = A.features(data["clips"][:-3], len(flags))
    fixed = tuple(old[k][-1] for k in ("sums", "counts", "high"))
    accepted = np.fromiter((Q.admit(x, f, *fixed, Q.REFUSE)[0] != Q.REFUSE
                            for x, f in zip(keys, flags, strict=True)), dtype=bool)
    return Q.diagnostic_counts(labels, accepted)


def first(mask):
    ids = np.flatnonzero(mask)
    return int(ids[0]+1) if len(ids) else None


def recruitment(record, written):
    spare = record["counts"].shape[1]-1
    requests, held = record["requests"], record["held"]
    entered = requests & ~held
    require(entered.sum() <= 1 and not np.any(held & ~requests)
            and np.all(written[held] == spare+1), "Invalid provisional learning")
    committed = first(entered)
    first_write, d_write = first(written == spare), first(written == 1)
    require(first_write == committed, "First spare update must be at commitment")
    if committed is not None:
        require(committed >= 32 and requests[committed-32:committed].all()
                and not requests[committed:].any(), "Wrong first-key timing")
    early = first_write is not None and first_write <= 500 and (d_write is None or first_write < d_write)
    return dict(committed=committed, first_spare=first_write, first_d_write=d_write, early=early,
                requests=int(requests.sum()), held=int(held.sum()),
                uncommitted=int(held.sum())-(31 if committed else 0))


def decision(result, events, ticks=Q.SAVES):
    result.update(events)
    failed = []
    for t in ticks:
        row = result["rows"][str(t)]
        row["paddle_passed"] = row["paddle"] >= 70
        row["complete"] = row["passed"] and row["paddle_passed"]
        if t >= 24000 and not row["paddle_passed"]:
            failed.append(t)
    result["paddle_failed"] = failed
    result["paddle_passed"] = not failed
    result["advance"] = result["retained"] and result["learned"] and not failed and events["early"]
    result["complete_failed"] = sorted(set(failed + result["failed"]))
    return result


def audit(out, start, cal, court, prior, vision, discs, parent, workers, replay):
    require(workers >= 1, "Expected positive worker count")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Changed calibration")
    limit = bounds["thresholds"]["Maximum"]
    inherited, old = Q.resume(start, ids)
    initial = append_private(inherited, base, ids)
    data = Q.arrays(court, Q.COURT)
    known = diagnostic(prior, old, limit)
    flags = data["loss"].sum(1) > limit
    record = route(A.features(data["clips"], len(flags)), flags, old)
    selected = record["chosen"]
    written = Q.writes(old["chosen"], selected, len(initial[2]))
    events = recruitment(record, written)
    checkpoint = A.digest(start/"Steady"/"240000.npz")
    costs, device = Q.training(out, data["frames"], written, source, checkpoint, arm="Vacant", n=4)
    states = Q.checkpoints(out, ids, initial, written)
    print("Checked four sets of clocks and private values, first writes and requests", events, flush=True)
    if replay:
        codec, net = V.initial(vision, "cuda")
        Q.replay_first(codec, net, base, ids, data["frames"], written, costs, states)
        print("Independent replay matched at 500 and 1000", flush=True)
    history, targets = B.open_cases()
    Q.verify_selection(out, parent, model, history, record)
    rows = Q.readings(out, court, model, base, ids, states, record, history, targets, workers)
    result = Q.summarize(rows, known, flags, selected, written, states)
    result = decision(result, events)
    result.update(device=device, resume_sha256=checkpoint)
    archive(out/"summary.json", result, False)
    print("Retained, learned ball, sustained paddle, early spare", result["retained"], result["learned"],
          result["paddle_passed"], result["early"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "start", "cal", "court", "prior", "vision", "discs", "parent"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--replay", action="store_true")
    audit(**vars(p.parse_args()))
