"""Task 00493. Compare learning a command map with updating the movement predictor."""
import numpy as np

import mazecursor as maze
from navprobe import present
from navswitch_gallery import COMMANDS, MODES, TIMES, cell
from paired_eval import boards
from priming_audit import require
import square_world as strip


def snapshot(t, adapter):
    return ("step" if adapter else "fixed")+str(t) if t else "start"


def read(out, switch, report):
    with np.load(out/"state.npz", allow_pickle=False) as f, np.load(switch/"state.npz", allow_pickle=False) as g:
        for key in ("states", "starts", "maze", "next"):
            np.testing.assert_array_equal(f[key], g[key])
        starts, states, dest = f["starts"], f["states"], f["next"]
        ids = np.flatnonzero((states == starts[f["maze"]]).all(1))
    np.testing.assert_array_equal(states[ids], starts)
    truth = dict(A=states[dest], B=states[dest[:, [0, 1, 3, 2]]])
    conflict = truth["A"][:, :, 0] != truth["B"][:, :, 0]
    rows = {}
    for adapter, root, scores in ((False, switch, report["control"]), (True, out, report["movement"])):
        for t in TIMES:
            key = snapshot(t, adapter)
            joint = conflict.copy()
            for mode in MODES:
                with np.load(root/key/f"{mode}.npz", allow_pickle=False) as f:
                    pixels, pred = f["samples"], f["predictions"]
                    mapping = f["map"].tolist() if adapter else None
                np.testing.assert_array_equal(boards(pixels), pred[ids])
                exact = (pred == truth[mode]).all(-1)
                joint &= exact
                require(scores[key][mode]["conflict"] == (exact & conflict).sum(), "Incorrect conflict count")
                rows[adapter, t, mode] = dict(images=pixels, cursor=pred[ids, :, 0],
                                              exact=exact[ids], mapping=mapping)
            require((joint.sum(), conflict.sum()) == (scores[key]["both"], scores[key]["n"]),
                    "Wrong paired accuracy")
    return starts, {mode: truth[mode][ids] for mode in MODES}, conflict[ids], rows


def select(starts, truth, conflict, rows):
    """Pair every command with its opposite mapping on exactly the same opening."""
    c = starts[:, 0]
    moved = {k: truth[k][:, :, 0] != c[:, None] for k in MODES}
    edge = np.array(maze.ADJ)[c] == c[:, None]
    both = rows[True, TIMES[-1], "A"]["exact"] & rows[True, TIMES[-1], "B"]["exact"]
    chosen = {}
    for mask in (moved["A"] & moved["B"], ~moved["A"] & ~edge,
                 ~moved["A"] & edge, ~both, ~moved["B"]):
        valid = conflict & mask
        if chosen:
            valid[list(chosen)] = False
        ids, commands = np.nonzero(valid)
        if len(ids):
            preferred = np.flatnonzero(commands == 2+len(chosen)%2)
            j = int(preferred[0]) if len(preferred) else 0
            chosen[int(ids[j])] = int(commands[j])
        if len(chosen) == 4:
            break
    require(len(chosen) >= 2, "Not enough distinct horizontal conflicts")
    return chosen


def example(i, action, mode, starts, truth, rows, report):
    goal = truth[mode][i, action]
    actual = maze.frame(goal)
    if mode == "B":
        for x in strip.X[2:4]:
            actual[strip.Y:strip.Y+8, x:x+8] = strip.ON
    origin, dest = cell(starts[i, 0]), cell(goal[0])
    command = COMMANDS[action]
    label = f"{mode} · Maze {i+1} · {command}"
    a, b = (cell(truth[key][i, action, 0]) for key in MODES)
    description = (f"From {origin}, {command} ends at {a} under A and {b} under B. "
                   "The two bright squares signal B. Each step is a training checkpoint.")
    steps = []
    for t in TIMES:
        frames, captions = [actual], [f"Real {mode} · {command} · {origin} → {dest}"]
        for adapter, title in ((False, "Retrained"), (True, "Adapter")):
            sample = rows[adapter, t, mode]
            frames.append(sample["images"][i, action])
            status = "Exact" if sample["exact"][i, action] else "Wrong"
            captions.append(f'{title} · Cursor {cell(sample["cursor"][i, action])} · {status}')
        mapped = COMMANDS[rows[True, t, mode]["mapping"][action]]
        rates = []
        for adapter, key in ((False, "control"), (True, "movement")):
            counts = report[key][snapshot(t, adapter)]
            rates.append(f'{counts[mode]["conflict"]/counts["n"]:.2%}')
        text = (f"{t:,} B updates · Adapter sends {command} → {mapped} · All {mode} conflicts · "
                f"Retrained {rates[0]} / Adapter {rates[1]}")
        steps.append((frames, captions, text))
    return label, description, steps


def gallery(out, report, switch):
    starts, truth, conflict, rows = read(out, switch, report)
    examples = [example(i, action, mode, starts, truth, rows, report)
                for i, action in select(starts, truth, conflict, rows).items() for mode in MODES]
    n = report["movement"]["start"]["n"]
    metrics = []
    for label, key, step in (("Shared start", "movement", "start"),
                             ("Retrained predictor · 2,000", "control", "fixed2000"),
                             ("Adapter · 100", "movement", "step100"),
                             ("Adapter · 500", "movement", "step500"),
                             ("Adapter · 2,000", "movement", "step2000")):
        q = report[key][step]
        metrics.append([label, "  /  ".join(f"{x/n:.2%}" for x in
                                            (q["A"]["conflict"], q["B"]["conflict"], q["both"]))])
    counts = [report[key][m]["solved"] for key in ("control_plans", "plans") for m in MODES]
    present(out, 478, "Can a command map preserve both control rules?",
            f"Exact boards on {n:,} conflicting commands    ·    Original A  /  Reversed B  /  Both",
            metrics, ["“Both” counts commands predicted correctly in both modes at the same position. Only B supplies updates.",
                      "The retrained model changes movement weights. The adapter uses lamp brightness to remap commands.",
                      f"Four-step planning on {len(starts)} mazes per mode (A / B)    ·    "
                      f"Retrained {counts[0]} / {counts[1]} solved    ·    Adapter {counts[2]} / {counts[3]} solved"],
            examples)
