"""Task 00379. Relate each visit's predictions to access and later confirmation."""
import argparse
import json
from pathlib import Path

import numpy as np

import buffer_check as H
from folio_eval import archive
from priming_audit import require
from sevenback_inputs import ARMS, LENGTH, TICKS, WORLDS
from seventh_route import IDLE

SLOTS = (IDLE, IDLE, 1, 2, 0, 3, 4)
MEASURE = ("joint", "Discs", "DG", "E", "paddle", "DF", "DG")


def score(row, metric):
    if metric == "paddle":
        p = row[metric]
        return 100 * p["hits"] / p["n"]
    return row["pct"][metric]


def delay(mask):
    indices = np.flatnonzero(mask)
    return int(indices[0]) + 1 if len(indices) else None


def confirmations(writes, prior, promoted):
    """Give each retained source update its one-based confirmation tick.

    Motion and letter visits can end before the block is promoted. Negative
    source indices are the previous experiment and receive no new credit.
    """
    ledger = H.ledger(np.concatenate((prior, writes)), IDLE)
    status = ledger["status"][len(prior):]
    when = np.zeros(len(writes), np.int64)
    for tick in np.flatnonzero(promoted) + 1:
        when[max(0, tick-64):max(0, tick-32)] = tick
    np.testing.assert_array_equal(when > 0, status == H.STORED)
    return status, when


def labels_by_time(labels):
    # The first observation follows a real G visit. Account for more than
    # one change inside a 32-frame window even if a future schedule is faster.
    previous = np.r_[np.uint8(6), labels]
    switches = np.where(previous[1:] != previous[:-1], np.arange(len(labels)), -32)
    age = np.arange(len(labels)) - np.maximum.accumulate(switches)
    return age >= 31


def visits(folder, prior, stream, attribution=confirmations):
    with np.load(folder / "selection.npz") as data:
        writes, promoted, chosen = (data[k] for k in ("writes", "promoted", "chosen"))
        status, when = attribution(writes, prior, promoted)
        np.testing.assert_array_equal(data["incorporated"], when > 0)
    with np.load(folder / "events.npz") as events:
        cold, evicted, residents = (events[k] for k in ("cold", "evicted", "residents"))
    reduced = np.load(folder / "cold_rate.npy")
    correct = labels_by_time(stream["labels"]) & (writes < IDLE)
    correct &= writes == np.array(SLOTS)[stream["labels"]]
    rows = {(prefix, t): json.loads((folder / f"{prefix}score_{t}.json").read_text())["Key"]
            for t in TICKS for prefix in ("", "permanent_")}
    start, results = 0, []
    last = {6: 0}
    for i, (world, n) in enumerate(zip(stream["order"], stream["lengths"], strict=True)):
        end = start + int(n)
        window = slice(start, end)
        slot, metric = SLOTS[world], MEASURE[world]
        new = correct[window]
        retained = when[window][new & (when[window] > 0)]
        first = int(retained.min()) - start if len(retained) else None
        resident = residents[start-1] if start else np.array([4], np.uint8)
        data = dict(visit=i+1, world=WORLDS[world], start=start, end=end, length=int(n),
                    absence=start-last[world] if world in last else None,
                    metric=metric, writer=None if slot == IDLE else slot,
                    warm_entry=bool(slot in resident) if slot != IDLE else None,
                    first_write=delay(new), first_confirmation=first if first and first <= n else None,
                    first_eventual_confirmation=first,
                    retained_by_exit=int((retained <= end).sum()), retained=int(len(retained)),
                    correct_writes=int(new.sum()), total_writes=int((writes[window] < IDLE).sum()),
                    refused=int((chosen[window] == 255).sum()), cold=int((cold[window] & new).sum()),
                    reduced=int((reduced[window] & new).sum()),
                    evictions=int((evicted[window] < IDLE).sum()),
                    **H.counts(status[window]))
        for label, tick in (("before", start), ("mid", start+384 if n > 384 else None), ("after", end)):
            for mode, prefix in (("", ""), ("kept_", "permanent_")):
                data[mode+label] = score(rows[prefix, tick], metric) if tick is not None else None
        results.append(data)
        last[world] = start = end
    require(start == LENGTH and len(results) == 84, "Incomplete visits")
    return results


def evaluate(out, seventh):
    with np.load(seventh / "Trade/selection.npz") as old:
        prior = old["writes"]
    with np.load(out / "stream.npz") as stream:
        records = {arm: visits(out / arm, prior, stream) for arm in ARMS}
    for a, b in zip(*records.values(), strict=True):
        for k in ("world", "start", "end", "first_write", "first_confirmation", "retained"):
            require(a[k] == b[k], "Arms have different opportunities")
    archive(out / "visits.json", records, False)
    for arm, data in records.items():
        print(arm, "visits", len(data), "confirmed by exit",
              sum(row["first_confirmation"] is not None for row in data),
              "cold starts on correct writes", sum(row["cold"] for row in data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "seventh"):
        p.add_argument("--" + k, type=Path, required=True)
    evaluate(**vars(p.parse_args()))
