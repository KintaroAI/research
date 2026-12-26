"""Task 469. Score imagined consequences against the commands actually supplied."""
import numpy as np

import eight
import mazecursor as maze
from mazecursor_eval import trace
from paired_eval import boards
from priming_audit import require

HORIZONS = (4, 8, 16, 32)
KINDS = ("moved", "wall", "edge", "missed", "blocked")


def outcomes(starts, actions, results):
    """Replay independently. A successful click has no predictable next board."""
    after, _, hit, _, _ = trace(starts, actions)
    active = actions >= 0
    step = np.arange(1, actions.shape[1]+1)
    scored = active & (step != hit[:, None])
    previous = np.column_stack((starts[:, 0], after[:, :-1, 0]))
    moved = scored & (previous != after[:, :, 0])
    missed = scored & (actions == 4)
    blocked = scored & ~moved & ~missed
    edge = np.zeros_like(blocked)
    i, j = np.nonzero(blocked)
    edge[i, j] = np.asarray(maze.ADJ)[previous[i, j], actions[i, j]] == previous[i, j]
    decoded = boards(results)
    decoded[~active] = -1
    exact = scored & (decoded == after).all(-1)
    echoed = scored & (eight.actions(results) == actions)
    wrong = scored & ~exact
    first = np.where(wrong.any(1), wrong.argmax(1)+1, 0).astype(np.int16)
    return dict(after=after, hit=hit, decoded=decoded, scored=scored, exact=exact, moved=moved,
                blocked=blocked, missed=missed, wall=blocked & ~edge, edge=edge, echoed=echoed,
                first_error=first)


def schedule(wall):
    """Read timing from actual simulator collisions, independently of the script builder."""
    t = np.arange(4, wall.shape[1]+1, 4)
    require((wall.sum(1) == len(t)).all(), "Expected one wall attempt per four steps")
    offset = (np.nonzero(wall)[1]+1).reshape(len(wall), -1)-t
    require((np.abs(offset) <= 1).all(), "Contact outside its allowed range")
    shifted = (offset != 0).any(1)
    return shifted, dict(shifted_starts=int(shifted.sum()), early=int((offset < 0).sum()),
                         late=int((offset > 0).sum()), on_time=int((offset == 0).sum()))


def horizon(rows, h):
    eligible = rows["scored"][:, h-1]
    finished = (rows["hit"] > 0) & (rows["hit"] <= h)
    require(np.array_equal(eligible, ~finished), "Incomplete history without a click")
    correct = rows["exact"][:, :h].all(1)
    moved = rows["moved"][:, :h].sum(1)
    counts = dict(eligible=int(eligible.sum()), exact=int(rows["exact"][:, h-1].sum()),
                  prefix=int(correct.sum()), finished=int(finished.sum()),
                  clean_finishes=int((finished & (rows["first_error"] == 0)).sum()))
    for name, group in (("all_moved", moved == h), ("half_moved", 2*moved >= h), ("no_moves", moved == 0)):
        counts[name] = int((group & eligible).sum())
        counts[name+"_prefix"] = int((group & correct).sum())
    return counts


def summary(starts, rows):
    """Step accuracy can recover. Prefixes require every consequence through that step."""
    exact, scored = rows["exact"], rows["scored"]
    first, hit = rows["first_error"], rows["hit"]
    step = np.arange(1, scored.shape[1]+1)
    errors = first[:, None] == step
    lengths = np.array([maze.distances(g, mask)[c] for c, g, mask in starts])
    stalls = rows["blocked"] | rows["missed"]
    arrived = rows["after"][:, :, 0] == starts[:, 1:2]
    total = dict(decisions=int((rows["actions"] >= 0).sum()), clicks=int((hit > 0).sum()),
                 clean_clicks=int(((hit > 0) & (first == 0)).sum()), shortest=int((hit == lengths+1).sum()),
                 reached=int(arrived.any(1).sum()), scored=int(scored.sum()), exact=int(exact.sum()),
                 echoed=int(rows["echoed"].sum()), stalls=int(stalls.sum()),
                 runs_stalled=int(stalls.any(1).sum()), complete=int(scored.all(1).sum()),
                 complete_exact=int(exact.all(1).sum()))
    flags = dict(count=scored, exact=exact, prefix=np.logical_and.accumulate(exact, axis=1),
                 echoed=rows["echoed"], first_error=errors, clicks=hit[:, None] == step)
    for name in KINDS:
        mask = rows[name]
        flags[name], flags[name+"_exact"] = mask, mask & exact
        total[name], total[name+"_exact"] = int(mask.sum()), int((mask & exact).sum())
        if name != "blocked":
            total["first_"+name] = int((errors & mask).sum())
    report = {k: v.sum(0).tolist() for k, v in flags.items()}
    report["totals"] = total
    report["horizon"] = {str(h): horizon(rows, h) for h in HORIZONS if h <= len(step)}
    return report


def paired(earlier, later):
    """Compare correctness only on fixed, identical command sequences."""
    for name in ("actions", "after"):
        np.testing.assert_array_equal(earlier[name], later[name], strict=True)
    require(earlier["scored"].all() and later["scored"].all(), "Unmatched decisions")

    def counts(a, b):
        return {k: mask.sum(0).tolist() for k, mask in
                (("both", a & b), ("gained", ~a & b), ("lost", a & ~b), ("neither", ~a & ~b))}

    a, b = earlier["exact"], later["exact"]
    return dict(exact=counts(a, b), prefix=counts(np.logical_and.accumulate(a, axis=1),
                                                 np.logical_and.accumulate(b, axis=1)))
