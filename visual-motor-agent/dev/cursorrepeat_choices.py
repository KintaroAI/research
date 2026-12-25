"""Task 00442. How often would the two policies disagree on identical predictions?"""
import argparse
from pathlib import Path

import numpy as np

from cursor_check import require
from cursorrepeat_scores import TEMP_RUN
from cursortemp_scores import schedule
from cursortemp_verify import CODES, sample, winner
from folio_eval import archive
from ratecontrol_check import manifest, verified


def choices(scores, temperature, uniform):
    result = winner(scores)
    active = temperature > 0
    result[active] = CODES[sample(scores[active], temperature[active], uniform[active])]
    return result


def compare(stream, arm):
    # Hold both predictions and observed history fixed. No hypothetical outcomes
    # are fed to the next decision.
    draws = stream["uniform"]
    repeats = stream["repeated"]
    starts = stream["reset"].copy()
    starts[1:] |= stream["credit"][:-1, 1].astype(bool)
    scores = stream["squares"].mean((1, 3, 4), dtype=np.float64)-.18*stream["familiarity"]
    temps = {k: schedule(k, starts, repeats) for k in ("Adaptive", "Repeat")}
    action = {k: choices(scores, t, draws) for k, t in temps.items()}
    np.testing.assert_array_equal(action[arm], stream["actions"], strict=True)
    same = temps["Repeat"] == temps["Adaptive"]
    changed = action["Repeat"] != action["Adaptive"]
    require(not (changed & same).any(), "Different commands at equal temperature")
    warm = temps["Repeat"] > 0
    return dict(total=int(changed.sum()), after_repeat=int((changed & warm).sum()),
                off_repeat=int((changed & ~warm).sum()), n=len(changed))


def run(out, temp_run):
    files = manifest(temp_run, TEMP_RUN)
    paths = dict(Adaptive=verified(temp_run, files, "arms/Adaptive/stream.npz"),
                 Repeat=out/"arms/Repeat/stream.npz")
    result = {}
    for name, path in paths.items():
        with np.load(path, allow_pickle=False) as stream:
            result[name] = compare(stream, name)
        print(name, result[name])
    archive(out/"choices.json", result, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "temp-run"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
