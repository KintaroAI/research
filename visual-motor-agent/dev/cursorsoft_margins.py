"""Task 00449. Describe how much randomness T=0.01 permits on recorded decisions."""
import argparse
from pathlib import Path

import numpy as np

from cursorsoft import ARMS, TEMP
from cursorsoft_scores import COMMANDS
from folio_eval import archive
from priming_audit import require


def describe(scores, greedy, actual, temp=TEMP):
    """Sum per-decision probabilities on this path. No new rollout is implied."""
    require(temp > 0 and len(scores) > 0 and np.isfinite(scores).all(), "Invalid scores")
    best = scores.argmax(axis=1)
    np.testing.assert_array_equal(np.asarray(list(COMMANDS), dtype="S1")[best], greedy)
    sorted_scores = np.sort(scores, axis=1)
    gaps = sorted_scores[:, -1]-sorted_scores[:, -2]
    require((gaps > 0).all(), "Ambiguous best command")
    odds = np.exp((sorted_scores[:, :-1]-sorted_scores[:, -1:])/temp).sum(axis=1)
    probability = odds/(1+odds)
    changed = np.not_equal(actual, greedy)
    uncertain = probability >= .01
    return dict(moves=len(gaps), changed=int(changed.sum()), median_gap=float(np.median(gaps)),
                median_p=float(np.median(probability)), probability_sum=float(probability.sum()),
                at_least_one_percent=int(uncertain.sum()), changed_there=int((changed & uncertain).sum()))


def run(out):
    results = {}
    for name in ARMS:
        with np.load(out/"arms"/name/"stream.npz", allow_pickle=False) as src:
            raw = src["squares"].mean((1, 3, 4), dtype=np.float64)
            adjusted = raw-.18*src["familiarity"]
            results[name] = describe(adjusted, src["greedy"], src["actions"])
    archive(out/"margins.json", dict(temperature=TEMP, on_recorded_paths=results), False)
    print(results, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
