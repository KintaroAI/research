"""Task 00460. Compare the eight frames issued at play time with subsequent real feedback."""
import argparse
from pathlib import Path

import numpy as np

from cursor_world import COMMANDS
from eight import SAVES, actions
from eight_eval import decode
from folio_eval import archive
from priming_audit import require
from square_world import X


def horizons(data, issued, decoded):
    """A click or timeout ends a scene. Its command is known but its replacement is random."""
    n = len(data["actions"])
    index = np.arange(n)[:, None] + np.arange(8)
    # Padding only supplies safe indices. It never enters a count or prefix.
    observed = index < n
    index = index.clip(max=n-1)
    refresh = (data["hit"] | data["timeout"])[index]
    events = refresh.cumsum(1)
    commands = observed & ((events - refresh) == 0)
    boards = observed & (events == 0)
    agreed = commands & (issued == data["actions"][index])
    actual = data["after"][index]
    copied = boards & (actual == data["before"][:, None]).all(-1)
    changed = boards & ~copied
    exact = boards & (decoded == actual).all(-1)
    joint = agreed & exact
    metrics = dict(commands=commands, agreed=agreed, boards=boards, exact=exact, copy=copied,
                   changed=changed, exact_changed=changed & exact, joint=joint,
                   joint_prefix=np.logical_and.accumulate(joint, axis=1))
    return {key: value.sum(0).tolist() for key, value in metrics.items()}


def score(data, forecasts):
    n = len(data["actions"])
    require(n > 0 and forecasts.shape == (n, 8, 64, 64) and forecasts.dtype == np.uint8,
            "Expected eight issued frames per decision")
    issued = actions(forecasts)
    np.testing.assert_array_equal(issued[:, 0], data["actions"], strict=True)
    np.testing.assert_array_equal(data["before"][1:], data["after"][:-1], strict=True)
    require(not (data["hit"] & data["timeout"]).any(), "Click and timeout overlap")
    brightness = np.stack([forecasts[:, 0, 4:12, x:x+8].sum((-2, -1), dtype=np.int32)
                           for x in X], axis=1)
    tied = (brightness == brightness.max(1, keepdims=True)).sum(1) > 1
    unchanged = (data["before"] == data["after"]).all(1)
    # Bound the temporary memory needed for sharp template classification.
    positions = np.concatenate([decode(forecasts[i:i+256]) for i in range(0, n, 256)])

    def counts(section):
        chosen = data["actions"][section]
        return dict(ticks=len(chosen), clicks=int(data["hit"][section].sum()),
                    timeouts=int(data["timeout"][section].sum()), ties=int(tied[section].sum()),
                    unchanged=int(unchanged[section].sum()),
                    commands={c: int((chosen == i).sum()) for i, c in enumerate(COMMANDS)})

    intervals = [dict(through_tick=min(i+1000, n), **counts(slice(i, i+1000))) for i in range(0, n, 1000)]
    return dict(**counts(slice(None)), by_1000=intervals, horizons=horizons(data, issued, positions))


def summarize(out):
    folder = out/"play"
    forecasts = np.load(folder/"forecasts.npy", mmap_mode="r", allow_pickle=False)
    require(len(forecasts) == SAVES["play"][-1], "Incomplete autonomous stream")
    with np.load(folder/"stream.npz", allow_pickle=False) as f:
        result = score(dict(f), forecasts)
    archive(folder/"issued.json", result, False)
    print("Live ticks", result["ticks"], "clicks", result["clicks"], "timeouts", result["timeouts"],
          "unchanged", result["unchanged"], "command ties", result["ties"], flush=True)
    print("Issued versus real", result["horizons"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    summarize(**vars(parser.parse_args()))
