"""Task 00492. Compare the same cursor, command and layout under both control mappings."""
import numpy as np

import mazecursor as maze
from navprobe import present
from paired_eval import boards
from priming_audit import require
import square_world as strip


TIMES = (0, 100, 500, 2000)
ARMS = ("fixed", "live")
MODES = ("A", "B")
COMMANDS = ("Up", "Down", "Left", "Right")


def cell(value):
    if value < 0:
        return {-1: "absent", -2: "multiple", -3: "unclear"}[int(value)]
    return chr(65+int(value)%6)+str(1+int(value)//6)


def snapshot(arm, t):
    return f"{arm}{t}" if t else "start"


def read(out, scores):
    with np.load(out/"state.npz", allow_pickle=False) as f:
        states, starts, dest = f["states"], f["starts"], f["next"]
        roots = np.flatnonzero((states == starts[f["maze"]]).all(1))
    np.testing.assert_array_equal(states[roots], starts)
    truth = dict(A=states[dest], B=states[dest[:, [0, 1, 3, 2]]])
    conflict = truth["A"][:, :, 0] != truth["B"][:, :, 0]
    samples = {}
    for key in ["start"]+[snapshot(a, t) for a in ARMS for t in TIMES[1:]]:
        joint = conflict.copy()
        require(scores[key]["n"] == conflict.sum() > 0, "Wrong number of control conflicts")
        for mode in MODES:
            with np.load(out/key/f"{mode}.npz", allow_pickle=False) as f:
                pixels, pred = f["samples"], f["predictions"]
                reconstructed = (f["decoded"][roots] == starts).all(1)
            np.testing.assert_array_equal(boards(pixels), pred[roots])
            exact = (pred == truth[mode]).all(2)
            require(scores[key][mode]["conflict"] == (exact & conflict).sum(), "Wrong conflict score")
            joint &= exact
            samples[key, mode] = dict(images=pixels, cursor=pred[roots, :, 0], exact=exact[roots],
                                      reconstructed=reconstructed)
        require(scores[key]["both"] == joint.sum(), "Wrong joint credit")
    return starts, {mode: truth[mode][roots] for mode in MODES}, conflict[roots], samples


def cases(conflict, samples):
    """Prefer changes on originally correct A movements. Preserve counterexamples."""
    start = samples["start", "A"]["exact"]
    fixed, live = (samples[snapshot(arm, TIMES[-1]), "A"]["exact"] for arm in ARMS)
    acquired = ~samples["start", "B"]["exact"]
    for arm in ARMS:
        acquired = acquired & samples[snapshot(arm, TIMES[-1]), "B"]["exact"]
    clean = np.logical_and.reduce([s["reconstructed"] for s in samples.values()])[:, None]
    chosen = {}
    for name, mask in (("Both lose A", start & ~fixed & ~live),
                       ("Only fixed keeps A", start & fixed & ~live),
                       ("Only live keeps A", start & ~fixed & live),
                       ("Both keep A", start & fixed & live),
                       ("Initial A error", ~start),
                       ("Control switch", conflict)):
        options = conflict & mask
        if chosen:
            options[list(chosen)] = False
        ids, actions = np.nonzero(options)
        if len(ids):
            # Prefer legible reconstructions and genuine acquisition of B in both branches.
            priority = 4*clean[ids, 0]+2*acquired[ids, actions]+(actions == 2+len(chosen)%2)
            k = int(priority.argmax())
            chosen[int(ids[k])] = (int(actions[k]), name)
        if len(chosen) == 4:
            break
    require(chosen, "No opening control conflicts")
    return chosen


def example(mode, i, a, reason, starts, truth, samples, scores):
    command = COMMANDS[a]
    goal = truth[mode][i, a]
    real = maze.frame(goal)
    if mode == "B":
        for x in strip.X[2:4]:
            real[strip.Y:strip.Y+8, x:x+8] = strip.ON
    origin, dest = cell(starts[i, 0]), cell(goal[0])
    opposite = cell(truth["A" if mode == "B" else "B"][i, a, 0])
    label = f"{mode} · Maze {i+1} · {command}"
    description = (f"{reason} at 2,000 updates. From {origin}, {command} ends at {dest} in this mode "
                   f"and {opposite} in the other. Each step is a checkpoint.")
    rows = []
    for t in TIMES:
        frames, captions = [real], [f"{mode} · {command} · {origin} → {dest}"]
        rates, issues = [], []
        for arm in ARMS:
            name, key = arm.capitalize(), snapshot(arm, t)
            q = samples[key, mode]
            frames.append(q["images"][i, a])
            status = "Exact" if q["exact"][i, a] else "Wrong"
            captions.append(f'{name} · Cursor {cell(q["cursor"][i, a])} · {status}')
            rates.append(f'{name} {scores[key][mode]["conflict"]/scores[key]["n"]:.2%}')
            if not q["reconstructed"][i]:
                issues.append(name)
        check = ("Input error in "+" and ".join(issues)) if issues else "Both inputs exact"
        text = f'{t:,} B updates · {check} · All {mode} conflicts · '+" / ".join(rates)
        rows.append((frames, captions, text))
    return label, description, rows


def gallery(out, report):
    scores = report["movement"]
    starts, truth, conflict, samples = read(out, scores)
    examples = [example(mode, i, a, why, starts, truth, samples, scores)
                for i, (a, why) in cases(conflict, samples).items() for mode in MODES]
    n = scores["start"]["n"]
    metrics = []
    for title, key in (("Shared start", "start"), ("Fixed at 500", "fixed500"),
                       ("Fixed at 2,000", "fixed2000"), ("Live at 500", "live500"), ("Live at 2,000", "live2000")):
        q = scores[key]
        metrics.append([title, "  /  ".join(f"{x/n:.2%}" for x in
                                         (q["A"]["conflict"], q["B"]["conflict"], q["both"]))])
    present(out, 477, "What survives the switch to reversed controls?",
            f"Full board accuracy on {n:,} conflicting commands    ·    Original A  /  Reversed B  /  Both",
            metrics, ["Both means correct in both modes for the same state and command. Two bright squares mark B.",
                      "Both movement models learn only B. Fixed freezes vision. Live updates the final encoder layer.",
                      "Paired examples illustrate retention and loss where available. Rates use all conflicting commands."],
            examples)
