"""Verify the recorded mix, restoration and the movie's selected examples."""
import argparse
import json
from pathlib import Path

import numpy as np

from loop_data import test as recordings
from loop_media import ARMS, BASE, TIMES, examples
from loop_scores import recall
from priming_scores import _read
from world.printed_world import ALPHABET

ROWS = dict(A=896, D=896, O=512, Discs=1024, R=1536, N=1536)


def route(name, row):
    sparse = name.startswith(("Budget", "Fatigue"))
    if set(row) != set(ROWS):
        raise ValueError("Incomplete route table")
    for kind, r in row.items():
        n = ROWS[kind]
        first, used, mass = (np.asarray(r[k]) for k in ("first", "used", "mass"))
        if not (n == r["n"] and 0 <= r["changed"] <= n and
                first.shape == used.shape == mass.shape == (4,) and
                first.sum() == n and used.sum() == (2 if sparse else 4)*n and
                np.all((0 <= first) & (first <= used) & (used <= n)) and
                np.isclose(mass.sum(), 1.) and np.all((0 <= mass) & (mass <= used/n+1e-6))):
            raise ValueError(f"Inconsistent activity on {name}/{kind}")


def check(out):
    routes = json.loads((out/"routes.json").read_text())
    if set(routes) | {"Original"} != set(json.loads((out/"summary.json").read_text())):
        raise ValueError("Activity and forecasts must use the same interventions")
    for name, row in routes.items():
        route(name, row)
    for arm in ARMS:
        for name in [arm+"_0", *(f"{arm}_{t}_restored" for t in TIMES)]:
            if routes[name] != routes[arm]:
                raise ValueError(f"{name} differs from calibration")
    if routes["Memory_swap"] != routes["Memory"]:
        raise ValueError("Direct state swap changed voting")
    history, future, prediction = examples(out/"visual.npz")
    for i, kind in enumerate(("R", "N")):
        x,y = next((x,y) for x,y in recordings(kind) if x.shape[1] == 36)
        sl = slice(2*i, 2*i+2)
        np.testing.assert_array_equal(history[sl], x[:2])
        np.testing.assert_array_equal(future[sl], y[:2])
        for j, name in enumerate((*BASE, *(k+"_24000" for k in ARMS))):
            with np.load(out/"pages"/(name+".npz")) as pages:
                np.testing.assert_array_equal(prediction[j, sl, 6], pages[kind][512:514])
    print("Branch counts, route restoration and all 32 displayed +7 pages matched")


    # Descriptive error analysis only. With identical cue pairs the novel
    # test key measures how often R receives the specific opposite answer.
    for arm in ARMS:
        for suffix in ("", "_restored"):
            name = arm+"_24000"+suffix
            with np.load(out/"pages"/(name+".npz")) as pages:
                r = pages["R"]
                row = recall(r, r)["counts"]
                if row["both"]["hits"]:
                    raise ValueError("Contradictory keys")
                ids = _read(r)
                same = int((ids[::2] == ids[1::2]).sum())
                valid = np.isin(ids, [ALPHABET.index(c) for c in "mn"])
                print(name, "R same glyph on both orders", same,
                      "individual m or n", int(valid.sum()), "of", ids.size)
                print(name, "R correct", row["R"]["hits"], "R reversed", row["N"]["hits"],
                      "out of", row["N"]["n"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    check(p.parse_args().out)
