"""Task 00496. Pair openings under two independent control reversals."""
import numpy as np

from navequal_gallery import CUES, render
from navprobe import present
from navswitch_gallery import COMMANDS, MODES, TIMES, cell
from paired_eval import boards
from priming_audit import require


RULES = {"A": (1, 0, 2, 3), "B": (0, 1, 3, 2)}


def read(out, report):
    with np.load(out/"state.npz", allow_pickle=False) as f:
        starts, states, dest = f["starts"], f["states"], f["next"]
        ids = np.flatnonzero((states == starts[f["maze"]]).all(1))
    np.testing.assert_array_equal(states[ids], starts)
    truth = {m: states[dest[:, RULES[m]]] for m in MODES}
    conflict = truth["A"][:, :, 0] != truth["B"][:, :, 0]
    snapshots = {}
    for t in TIMES:
        stage = f"step{t}" if t else "start"
        score = report["movement"][stage]
        joint = conflict.copy()
        for mode in MODES:
            with np.load(out/stage/f"{mode}.npz", allow_pickle=False) as f:
                mapping, frames, predicted = f["map"], f["samples"], f["predictions"]
            np.testing.assert_array_equal(boards(frames), predicted[ids])
            exact = (predicted == truth[mode]).all(2)
            joint &= exact
            require((exact & conflict).sum() == score[mode]["conflict"], "Incorrect command count")
            snapshots[t, mode] = (mapping, frames, exact[ids], predicted[ids, :, 0])
        require((joint.sum(), conflict.sum()) == (score["both"], score["n"]), "Incorrect paired count")
    return starts, {m: truth[m][ids] for m in MODES}, conflict[ids], snapshots


def select(starts, truth, conflict):
    """For each axis show a clear path and an asymmetric stop, independent of predictions."""
    both_move = (truth["A"][:, :, 0] != starts[:, :1]) & (truth["B"][:, :, 0] != starts[:, :1])
    used = np.zeros(len(starts), bool)
    for a in (0, 2, 1, 3):
        candidates = conflict[:, a] & ~used
        preferred = candidates & (both_move[:, a] == (a % 2 == 0))
        require(candidates.any(), "Missing control contrast")
        i = int(np.flatnonzero(preferred if preferred.any() else candidates)[0])
        used[i] = True
        yield i, a


def example(i, a, mode, starts, truth, snapshots):
    start, target = starts[i], truth[mode][i, a]
    before, actual = render(start, mode), render(target, mode)
    cue = " + ".join(COMMANDS[j] for j in CUES[mode])
    command, expected = COMMANDS[a], COMMANDS[RULES[mode][a]]
    label = f"{mode} · Maze {i+1} · {command}"
    description = (f"{cue} are lit. Pressing {command} should send {expected} to the predictor. "
                   "The same opening is tested at each checkpoint.")
    rows = []
    for t in TIMES:
        mapping, frames, exact, cursor = snapshots[t, mode]
        status = "Exact board" if exact[i, a] else "Board error"
        captions = [f"{mode} · {cue} lit · {cell(start[0])}",
                    f"Real · {command} · {cell(start[0])} → {cell(target[0])}",
                    f"Forecast {cell(cursor[i, a])} · {status}"]
        sent = [COMMANDS[snapshots[t, m][0][a]] for m in MODES]
        verdict = "correct" if mapping[a] == RULES[mode][a] else f"expected {expected}"
        text = (f"{t:,} A updates · {command} sends {sent[0]} in A and {sent[1]} in B"
                f" · Mapping in {mode} ({verdict})")
        rows.append(([before, actual, frames[i, a]], captions, text))
    return label, description, rows


def routes(out, report, n):
    solved, counts = {}, []
    for name, key in (("baseline", "reference_plans"), ("start", "start_plans"), ("", "plans")):
        for mode in MODES:
            with np.load(out/name/"plans"/f"{mode}.npz", allow_pickle=False) as f:
                hit = f["hit"] > 0
            require(hit.shape == (n,) and hit.sum() == report[key][mode]["solved"], "Incorrect solve count")
            solved[key, mode] = hit
        counts.append(" / ".join(str(solved[key, m].sum()) for m in MODES))
    pairs = []
    for mode in MODES:
        before, after = solved["start_plans", mode], solved["plans", mode]
        pairs.append(f"{mode} gained {(~before & after).sum()} and lost {(before & ~after).sum()}")
    return [f"Planner solves out of {n} (A / B) · Supplied {counts[0]} · Start {counts[1]} · Final {counts[2]}",
            "Solved mazes compared with the start    ·    " + "    ·    ".join(pairs)]


def gallery(out, report):
    starts, truth, conflict, snapshots = read(out, report)
    examples = [example(i, a, m, starts, truth, snapshots)
                for i, a in select(starts, truth, conflict) for m in MODES]
    n = report["ceiling"]["n"]

    def values(q):
        return "  /  ".join(f"{v/n:.2%}" for v in (q["A"]["conflict"], q["B"]["conflict"], q["both"]))

    metrics = [["Correct mapping supplied", values(report["ceiling"])]]
    for t in TIMES:
        label = f"{t:,} A updates" if t else "Before A training"
        metrics.append([label, values(report["movement"][f"step{t}" if t else "start"])])

    def change(mode, axis):
        stages = [report["movement"][k] for k in ("start", "step2000")]
        return " → ".join(f'{q[mode][axis+"_conflict"]/q["n_"+axis]:.2%}' for q in stages)

    notes = ["Both requires exact boards in both modes at the same position and command. Only A supplies training.",
             f'Conflicts by axis, start → final   ·   A vertical {change("A", "v")}   ·   B horizontal {change("B", "h")}',
             *routes(out, report, len(starts))]
    present(out, 481, "Can the adapter learn a second reversal?",
            f"Exact boards on {n:,} conflicting commands    ·    Vertical swap A  /  Horizontal swap B  /  Both",
            metrics, notes, examples)
