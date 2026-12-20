"""Task 00220. Score the restored specialists and independent spare on the four open recordings."""
from functools import partial

from fixed_mask import MASK_HASH, load_mask
import recruit_forecast as R
from recruit_forecast import (BATCH, C, CONTEXT, E, F, FIXED, KINDS, MODEL, RECENT, TICKS, WIDTH,
                              classify, digests, exam_for, held, marks, measure, orbit, orbit_exam,
                              score_orbit, select, selectors, validate)
from spare_plan import BRANCH, CHECKPOINTS, ROUTES, SPECS


def steps(run):
    return (BRANCH,) if SPECS[run][0] == "Base" else CHECKPOINTS


def active(out, model, route):
    """A and C have independent checkpoints with the same active coordinates."""
    mask, _ = load_mask(out, model)
    return ~mask if route == "discs" else mask


SPARE = R.Layout(SPECS, steps, MASK_HASH, active, "spare")
adapter = partial(R.adapter, layout=SPARE)
record = partial(R.record, layout=SPARE)
load = partial(R.load, layout=SPARE)


def evaluate(out, run, fingerprints, follow=False):
    R.score_all(out, run, fingerprints, follow, steps=steps, adapter=adapter, record=record, load=load)


if __name__ == "__main__":
    R.main(__doc__, SPECS, evaluate)
