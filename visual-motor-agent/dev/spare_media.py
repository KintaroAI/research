"""Task 00220. Compare Known, Plain and Novel on training visits and frozen forecasts.

--charts-only reads the event archives and skills.json. The movie replays
the first four origins of recording 1001 for seed 1 in all three worlds.
"""
from functools import partial
import json

import numpy as np

import recruit_media as M
import spare_forecast as F
import spare_plan as P


def triggers(events, seed):
    """Attribute surprise, opportunities and reassignments to the current pure newest row."""
    starts = events["starts"][:, 0]
    action, opened, surprise = (events[k] for k in ("action", "opportunity", "surprise"))
    if (starts.shape != (P.END-P.BRANCH,) or action.shape != starts.shape
            or opened.shape != starts.shape or surprise.shape != starts.shape
            or opened.dtype != bool or surprise.dtype != bool or not np.isin(action, range(4)).all()):
        raise ValueError("Unexpected Novel events")
    forced = action == 1
    after = slice(P.WITHDRAW-P.BRANCH, None)
    if (action[after].any() or opened[after].any() or ((forced | opened) & ~surprise).any()):
        raise ValueError("Unexpected Novel intervention")
    winner = events["error"][:, 0].argmin(1)
    if (forced & (winner == 2)).any():
        raise ValueError("Counted a natural C win as forced")
    np.testing.assert_array_equal(events["choice"][:, 0], np.where(forced, 2, winner))
    labels = P.labels(starts, seed, False)
    pure = starts//P.BLOCK == (starts+31)//P.BLOCK
    usable = pure & (starts+31 >= P.INTRO) & (starts+31 < P.WITHDRAW)
    result = {}
    for j, domain in enumerate(P.ROUTES):
        source = usable & (labels == j)
        if not source.any():
            raise ValueError(f"No pure newest rows for {domain}")
        result[domain] = surprise[source].mean(), opened[source].sum(), forced[source].sum()
    return result


def descriptions(out):
    lines = {d: [] for d in P.ROUTES}
    for seed in (1, 2):
        with np.load(out / f"Novel_s{seed}" / "events.npz", allow_pickle=False) as events:
            for d, (rate, opened, forced) in triggers(events, seed).items():
                lines[d].append(f"Seed {seed}  {M.percentage(rate)} surprise, {opened} starts, {forced:,} forced")
    return {d: "  /  ".join(parts) for d, parts in lines.items()}


def movie(out, marks, rows):
    context = "During training, Novel could give spare C up to 100 newest examples when A and B repeatedly made large errors."
    return M.scenes(out, marks, rows, F, P.RULES, partial(M.scene, rules=P.RULES, context=context))


def render(out, mixed, images, charts_only=False):
    rows = M.scores(json.loads((out / "skills.json").read_text()), P.RULES)
    M.assignment_chart(M.assignments(out, P.RULES), images / "assignments.png", P.RULES, descriptions(out), notes=[
        "Plain trains the lowest-error group. Novel can give C up to 100 newest examples after 48 surprises in 64 ticks.",
        "Surprise occurs when both A and B exceed their own 95th percentile of past winning errors.",
        "Bands show Novel on pure newest rows in visits 1–14. Starts count opportunities. Forced counts rows reassigned to C."
    ])
    M.forecast_chart(rows, images / "forecasts.png", P.RULES, notes=[
        "The spare C has the same connections as A and separate weights. Novel can assign C work when both A and B struggle."
    ])
    if not charts_only:
        M.write_movie(out / "videos" / "spare.mp4", movie(out, F.marks(mixed), rows))


if __name__ == "__main__":
    M.main(__doc__, render)
