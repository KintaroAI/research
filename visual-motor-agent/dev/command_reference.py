"""Cursor controls from archived predictors. Match shared forecasts and describe weight movement."""
import argparse
import json
from pathlib import Path

import numpy as np

from command_schedule import SCHEDULE, PARENT
from command_train import original, checked
from cursor_train import SAVES
from cursor_eval import vector
from folio_eval import archive
from priming_audit import require
from ratecontrol import manifest
from salience import WIDTH


def origins(number, parent, switch, recovery, switch_sha, recovery_sha):
    """Map a local arm to a set of verified source checkpoints, each by absolute tick."""
    files = manifest(parent, PARENT)
    if number == 408:
        return {"Mixed": {t: (parent, files) for t in (100000, 100032, 100500)}}
    if number == 409:
        return {name: {t: (parent, files) for t in ticks if t in SAVES}
                for name, ticks in SCHEDULE[number].items()}
    sources = {t: (parent, files) for t in SAVES}
    for n, root, arm in ((408, switch, "Mixed"), (409, recovery, "Return")):
        if root is None:
            raise ValueError("Supply the switch and recovery archives")
        keys = manifest(root, switch_sha if n == 408 else recovery_sha)
        subset = {k[len(arm)+1:]: v for k, v in keys.items() if k.startswith(arm+"/")}
        for t in SCHEDULE[n][arm]:
            if t in sources:
                require(subset[f"weights/{t}.npy"] == files[f"weights/{t}.npy"],
                        "Incompatible continuation")
            else:
                sources[t] = root/arm, subset
    require(set(sources) == set(SCHEDULE[410]["Ordinary"]), "Missing ordinary predictor")
    return {"Ordinary": sources}


def prepare(number, out, sources):
    if number == 408:
        return
    arm = "Initial" if number == 409 else "Ordinary"
    folder = out/arm
    (folder/"weights").mkdir(parents=True)
    for t, (root, entries) in sorted(sources[arm].items()):
        original(folder, root, t, entries)
    print("Loaded", len(sources[arm]), arm, "reference predictors")


def compare(out, sources):
    for arm, subset in sources.items():
        for t, (root, entries) in sorted(subset.items()):
            for name in (f"weights/{t}.npy", f"state_{t}.json", f"test_{t}.json"):
                path = checked(root, entries, name)
                require((out/arm/name).read_bytes() == path.read_bytes(),
                        f"Different {arm} {name}")
            name = f"forecasts/{t}.npz"
            with (np.load(checked(root, entries, name), allow_pickle=False) as ref,
                  np.load(out/arm/name, allow_pickle=False) as actual):
                require(set(actual) == set(ref), "Different control fields")
                for k in actual:
                    np.testing.assert_array_equal(actual[k], ref[k], strict=True)
        print("Matched every archived trajectory for", arm, sorted(subset))


def distance(a, b):
    """Relative net displacement in percent. Does not sum individual steps."""
    x = a.astype(np.float64)
    return float(100*np.sqrt(np.square(b-x).sum()/np.square(x).sum()))


def measure(out, number):
    rows = {}
    for arm, ticks in SCHEDULE[number].items():
        folder = out/arm
        start = vector(folder, ticks[0])
        taught = vector(folder, 100000) if 100000 in ticks else start
        row = dict(from_start={}, from_taught={})
        for t in ticks:
            w = vector(folder, t)
            row["from_start"][str(t)] = distance(start, w)
            if 100000 in ticks and t >= 100000:
                row["from_taught"][str(t)] = distance(taught, w)
        if number == 410:
            if arm in ("Random", "Thirty"):
                with np.load(folder/"optimizer/312000.npz", allow_pickle=False) as data:
                    steps = data["steps"]
                    row["writes"] = dict(ever=int(np.count_nonzero(steps)), low=int(steps.min()),
                                         high=int(steps.max()), mean=float(steps.mean()))
            else:
                row["writes"] = dict(ever=WIDTH, low=312000, high=312000, mean=312000.)
        rows[arm] = row
    archive(out/"movement.json", rows, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "check"))
    parser.add_argument("--number", required=True, type=int, choices=SCHEDULE)
    for k in ("out", "parent", "switch", "recovery"):
        parser.add_argument("--"+k, required=k in ("out", "parent"), type=Path)
    parser.add_argument("--switch-sha")
    parser.add_argument("--recovery-sha")
    args = parser.parse_args()
    sources = origins(args.number, args.parent, args.switch, args.recovery,
                      args.switch_sha, args.recovery_sha)
    if args.mode == "prepare":
        prepare(args.number, args.out, sources)
    else:
        compare(args.out, sources)
        measure(args.out, args.number)
