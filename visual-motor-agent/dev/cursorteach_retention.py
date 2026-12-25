"""Task 00444. Separate preserved obstacle wins from gains on initially missed layouts."""
import argparse
import json
from pathlib import Path

import numpy as np

from cursor_check import require
from cursorblock_world import TICKS
from cursorboost_scores import PRACTICE
from cursorteach_scores import LEARNERS, STUDENTS
from folio_eval import archive
from ratecontrol_check import manifest, verified


def overlap(initial, late):
    """Return counts for old and new layouts, tracking layout identities across ages."""
    require(initial.ndim == 1 and late.shape == (3, len(initial))
            and initial.dtype == late.dtype == bool, "Need three aligned sets of wins")

    def counts(flags):
        return dict(retained=int(np.count_nonzero(flags & initial)),
                    acquired=int(np.count_nonzero(flags & ~initial)))

    return dict(checks=[counts(row) for row in late], all_three=counts(late.all(axis=0)),
                any_check=counts(late.any(axis=0)))


def first_update(folders, source):
    def difference(x, y):
        delta = x.astype(np.float64)-y
        return dict(total=x.size, changed=int(np.count_nonzero(delta)),
                    maximum=float(np.max(np.abs(delta))))

    def read(path):
        with np.load(path, allow_pickle=False) as f:
            return f["weights"]

    archive_weights = read(source)
    control = read(folders["Control"]/"optimizer/1.npz")
    first = read(folders[STUDENTS[0]]/"optimizer/1.npz")
    for name in STUDENTS[1:]:
        np.testing.assert_array_equal(first, read(folders[name]/"optimizer/1.npz"), strict=True)
    return dict(student_vs_control=difference(first, control),
                student_vs_archive=difference(first, archive_weights),
                control_vs_archive=difference(control, archive_weights))


def run(out, practice):
    files = manifest(practice, PRACTICE)
    scores = json.loads((out/"summary.json").read_text())["arms"]
    teachers = json.loads((out/"teachers.json").read_text())
    folders = {"Constant": practice/"arms/Explorer", **{n: out/"arms"/n for n in LEARNERS}}
    source = verified(practice, files, "arms/Explorer/optimizer/1.npz")
    delta = first_update(folders, source)
    with np.load(verified(practice, files, "arms/Explorer/forecasts/block_0.npz"),
                 allow_pickle=False) as f:
        initial, layouts = f["hit"] > 0, f["starts"]
    require(initial.shape == (360,) and initial.sum() == 46, "Unexpected initial ability")
    ticks = TICKS[-3:]
    result = {}
    folders.update({n+"Teacher": out/"teachers"/n for n in teachers})
    for name, folder in folders.items():
        actor = name.removesuffix("Teacher")
        wins = []
        for tick in ticks:
            path = f"forecasts/block_{tick}.npz"
            if name == "Constant":
                path = verified(practice, files, "arms/Explorer/"+path)
            elif actor != name:
                path = folder/f"block_{tick}.npz"
            else:
                path = folder/path
            with np.load(path, allow_pickle=False) as f:
                np.testing.assert_array_equal(layouts, f["starts"], strict=True)
                wins.append(f["hit"] > 0)
            key = str(tick)
            n = teachers[actor][key]["obstacles"] if actor != name else scores[name]["scores"][key]["block"]["hit"]
            require(wins[-1].sum() == n, "Inconsistent win count")
        result[name] = overlap(initial, np.stack(wins))
    archive(out/"retention.json", dict(ticks=list(ticks), first_update=delta, arms=result), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "practice"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
