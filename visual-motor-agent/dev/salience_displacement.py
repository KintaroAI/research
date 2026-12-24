"""Supplement to task 00418. Compare parameter displacement between saved endpoints."""
import argparse
import json
from pathlib import Path

import numpy as np

from folio_eval import archive
from salience import ARMS
from salience_scores import LATE
from tencontest_eval import weights


def displacement(folder, start, stop):
    def read(t):
        key = json.loads((folder/f"state_{t}.json").read_text())["weights"]
        return weights(folder, key).astype(np.float64)
    before = read(start)
    return float(100*np.linalg.norm(read(stop)-before)/np.linalg.norm(before))


def run(out):
    result = {}
    for arm in ARMS:
        folder = out/arm
        late = [displacement(folder, t-2000, t) for t in LATE]
        result[arm] = dict(first_500=displacement(folder, 4000, 4500),
                           first_visit=displacement(folder, 4000, 6000),
                           late_visits=late, late_mean=sum(late)/len(late),
                           full_run=displacement(folder, 0, 60000))
    archive(out/"movement.json", result, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
