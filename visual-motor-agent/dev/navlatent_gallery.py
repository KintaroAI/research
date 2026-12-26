"""Matched 32-step code dreams for the shared navigation viewer."""
import numpy as np

import mazecursor as maze
from navprobe import present
from paired import probes
from paired_eval import boards
from priming_audit import require


SCRIPTS = ("walk", "wall", "random")
LABELS = ("Legal walk", "Wall attempts", "Random directions")


WORDS = ("Up", "Down", "Left", "Right")

def coordinate(k):
    return chr(65+int(k) % 6)+str(1+int(k)//6)


def trajectory(out, name, starts, report):
    """Check the stored fourth-slot images against each physical outcome."""
    with np.load(out/f"{name}.npz", allow_pickle=False) as f:
        actions, pixels = f["actions"], f["pixels"]
    require(actions.shape == (len(starts), 32) and ((actions >= 0) & (actions < 4)).all(),
            "Expected 32 directions per start")
    require(pixels.dtype == np.uint8 and pixels.shape == (*actions.shape, 64, 64), "Missing images")
    states = np.empty((len(starts), 33, 3), np.int64)
    states[:, 0] = starts
    for i, (cell, goal, walls) in enumerate(starts):
        for k, move in enumerate(actions[i], 1):
            cell = maze.move(cell, move, walls)
            states[i, k] = (cell, goal, walls)
    decoded = np.concatenate([boards(batch) for batch in np.array_split(pixels, 12) if len(batch)])
    match = (decoded == states[:, 1:]).all(-1)
    intact = np.logical_and.accumulate(match, axis=1)
    for h in (1, 4, 8, 16, 32):
        score = report["scripts"][name][str(h)]
        require((intact[:, h-1].sum(), match[:, h-1].sum()) == (score["intact"], score["last"]),
                "Script disagrees with report")
    return dict(states=states, actions=actions, pixels=pixels, decoded=decoded,
                match=match, prefix=intact.sum(1))


def example(data, index, label, lamps):
    n = int(data["prefix"][index])
    result = "All 32 boards match." if n == 32 else f"First board error at step {n+1}."
    description = result+" Only the initial board and the subsequent directions enter the model."
    states = data["states"][index]
    rows = []
    for k, move in enumerate(data["actions"][index]):
        a = int(move)
        c, dest = int(states[k, 0]), int(states[k+1, 0])
        kind = "Moved" if c != dest else "Edge" if maze.ADJ[c][a] == c else "Wall"
        pred = int(data["decoded"][index, k, 0])
        pos = coordinate(pred) if pred >= 0 else {-1: "absent", -2: "multiple", -3: "ambiguous"}[pred]
        condition = "Exact board" if data["match"][index, k] else "Board error"
        timing = "First error" if k == n else f"{n} correct before first error" if k > n else "Intact so far"
        rows.append(([maze.frame(states[k]), maze.frame(states[k+1], a, lamps[k]), data["pixels"][index, k]],
                     [f"Real before · {coordinate(c)}", f"{WORDS[a]} · Real {coordinate(dest)}",
                      f"Dream cursor · {pos}"], f"{kind} · {condition} · {timing}"))
    return f"{label} · Maze {index+1}", description, rows


def gallery(out, report, number=473):
    """Use one common start closest to the three median intact lengths."""
    with np.load(out/"open.npz", allow_pickle=False) as f:
        starts = f["starts"]
    probe = probes()
    np.testing.assert_array_equal(starts, probe["starts"])
    runs = [trajectory(out, name, starts, report) for name in SCRIPTS]
    lengths = np.stack([r["prefix"] for r in runs])
    index = int(np.abs(lengths-np.median(lengths, axis=1, keepdims=True)).sum(0).argmin())
    examples = [example(r, index, name, probe["lights"][index])
                for name, r in zip(LABELS, runs, strict=True)]
    metrics = []
    for h in (1, 4, 8, 16, 32):
        label = "Through one move" if h == 1 else f"Through {h} moves"
        values = [str(report["scripts"][key][str(h)]["intact"]) for key in SCRIPTS]
        metrics.append([label, "  /  ".join(values)])
    present(out, number, "How long do imagined boards stay correct?",
            f"Intact sequences out of {len(starts)} mazes per script    ·    Walk  /  Wall  /  Random",
            metrics, ["The bright square on the middle panel marks the scripted direction. No simulator feedback enters the dream.",
                      "A single example maze was chosen for its proximity to the three median error-free lengths."],
            examples)
