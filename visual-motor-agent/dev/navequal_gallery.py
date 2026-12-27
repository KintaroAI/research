"""Task 00494. Match commands and positions while changing which two lamps are lit."""
import numpy as np

import mazecursor as maze
from navprobe import present
from navswitch_gallery import COMMANDS, MODES, TIMES, cell
from paired_eval import boards
from priming_audit import require
import square_world as strip


CUES = {"A": (0, 1), "B": (2, 3)}
CORRECT = {"A": (0, 1, 2, 3), "B": (0, 1, 3, 2)}


def render(state, mode):
    """The cue marks the mode. A command never replaces either bright square."""
    panel = maze.frame(state)
    for j in CUES[mode]:
        x = strip.X[j]
        panel[strip.Y:strip.Y+8, x:x+8] = strip.ON
    return panel


def read(out, report):
    with np.load(out/"state.npz", allow_pickle=False) as f:
        starts, states, dest = f["starts"], f["states"], f["next"]
        ids = np.flatnonzero((states == starts[f["maze"]]).all(1))
    np.testing.assert_array_equal(states[ids], starts)
    truth = {m: states[dest[:, CORRECT[m]]] for m in MODES}
    conflict = truth["A"][:, :, 0] != truth["B"][:, :, 0]
    samples, reference = {}, {}
    ceiling = conflict.copy()
    for m in MODES:
        with np.load(out/"baseline"/f"{m}.npz", allow_pickle=False) as f:
            reference[m] = f["predictions"]
        exact = (reference[m][:, CORRECT[m]] == truth[m]).all(2)
        require((exact & conflict).sum() == report["ceiling"][m]["conflict"], "Wrong mapping reference")
        ceiling &= exact
    require(ceiling.sum() == report["ceiling"]["both"], "Wrong reference intersection")
    for t in TIMES:
        stage = f"step{t}" if t else "start"
        counts = report["movement"][stage]
        joint = conflict.copy()
        for m in MODES:
            with np.load(out/stage/f"{m}.npz", allow_pickle=False) as f:
                mapping, frames, predicted = f["map"], f["samples"], f["predictions"]
            np.testing.assert_array_equal(predicted, reference[m][:, mapping])
            np.testing.assert_array_equal(boards(frames), predicted[ids])
            exact = (predicted == truth[m]).all(2)
            joint &= exact
            require((exact & conflict).sum() == counts[m]["conflict"], "Wrong conflict count")
            samples[t, m] = dict(mapping=mapping, frames=frames, exact=exact[ids], cursor=predicted[ids, :, 0])
        require((joint.sum(), conflict.sum()) == (counts["both"], counts["n"]), "Wrong intersection")
    return starts, {m: truth[m][ids] for m in MODES}, conflict[ids], samples


def select(starts, truth, conflict, samples):
    """Seek clear movement, a wall, an edge and a residual miss or vertical control."""
    c = starts[:, :1]
    moved = {m: truth[m][:, :, 0] != c for m in MODES}
    edge = np.asarray(maze.ADJ)[c[:, 0]] == c
    missed = ~(samples[TIMES[-1], "A"]["exact"] & samples[TIMES[-1], "B"]["exact"])
    vertical = np.arange(4) < 2
    selected = {}
    for group, preferred in ((conflict & moved["A"] & moved["B"], 2),
                             (conflict & ~moved["A"] & ~edge, 3),
                             (conflict & ~moved["A"] & edge, 2),
                             (missed, 3), (vertical & moved["A"], 0)):
        mask = group.copy()
        mask[list(selected)] = False
        i, a = np.nonzero(mask)
        if len(i):
            j = int(np.argmax(a == preferred))
            selected[int(i[j])] = int(a[j])
        if len(selected) == 4:
            break
    require(len(selected) >= 2, "Missing open control contrasts")
    return selected


def example(i, action, mode, starts, truth, samples):
    start = starts[i]
    before, actual = render(start, mode), render(truth[mode][i, action], mode)
    other = "B" if mode == "A" else "A"
    require(before.sum() == render(start, other).sum(), "Unmatched brightness")
    command = COMMANDS[action]
    cue = " + ".join(COMMANDS[a] for a in CUES[mode])
    origin = cell(start[0])
    dest = cell(truth[mode][i, action, 0])
    expected = COMMANDS[CORRECT[mode][action]]
    label = f"{mode} · Maze {i+1} · {command}"
    description = (f"{cue} are lit. The attempted command is {command}. "
                   f"The correct mapping sends {expected} to the movement model. Each step is a checkpoint.")
    rows = []
    for t in TIMES:
        q = samples[t, mode]
        actual_map = COMMANDS[q["mapping"][action]]
        status = "Exact board" if q["exact"][i, action] else "Board error"
        captions = [f"{mode} · {cue} lit · {origin}", f"Real · {command} · {origin} → {dest}",
                    f'Forecast {cell(q["cursor"][i, action])} · {status}']
        frames = [before, actual, q["frames"][i, action]]
        verdict = "correct mapping" if actual_map == expected else f"expected {expected}"
        text = (f"{t:,} B updates · {mode} maps {command} → {actual_map} ({verdict}) · "
                f'{other} maps {command} → {COMMANDS[samples[t, other]["mapping"][action]]}')
        rows.append((frames, captions, text))
    return label, description, rows


def gallery(out, report):
    starts, truth, conflict, samples = read(out, report)
    examples = [example(i, a, mode, starts, truth, samples)
                for i, a in select(starts, truth, conflict, samples).items() for mode in MODES]
    n = report["ceiling"]["n"]

    def scores(q):
        return "  /  ".join(f"{v/n:.2%}" for v in (q["A"]["conflict"], q["B"]["conflict"], q["both"]))

    metrics = [["Correct mapping supplied", scores(report["ceiling"])]]
    for t in TIMES:
        label = f"{t:,} B updates" if t else "Before training"
        metrics.append([label, scores(report["movement"][f"step{t}" if t else "start"])])
    old = scores(report["prior_movement"]["step2000"])
    solves = [report[key][m]["solved"] for key in ("reference_plans", "plans") for m in MODES]
    present(out, 479, "Can equal brightness preserve both control rules?",
            f"Exact boards on {n:,} conflicting commands    ·    Original A  /  Reversed B  /  Both",
            metrics, ["Both means correct under both cues at the same position for the same command. Only B supplies training.",
                      "A lights Up and Down. B lights Left and Right. The lamps indicate the mode, separately from the action.",
                      f"Previous unequal brightness test at 2,000 updates (A / B / Both)    ·    {old}",
                      f"Four-step planner solves out of {len(starts)} (A / B)    ·    Reference {solves[0]} / {solves[1]}"
                      f"    ·    Learned {solves[2]} / {solves[3]}"], examples)
