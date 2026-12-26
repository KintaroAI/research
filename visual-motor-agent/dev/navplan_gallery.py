"""Open maze examples for the one- and four-direction planners, tasks 490 and 491."""
import numpy as np

import mazecursor as maze
from navprobe import present
from paired import probes
from paired_eval import boards
from priming_audit import require


ARMS = ("one", "four")
WORDS = ("Up", "Down", "Left", "Right", "Click")


def read(path, state, report):
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in ("played", "actions", "hit", "plan", "arrival", "pixels")}
    played, hit = data["played"], data["hit"]
    require((played[:, 0] >= 0).all(), "Missing planner start")
    np.testing.assert_array_equal(state["states"][played[:, 0]], state["starts"])
    shortest = hit == state["truth"][played[:, 0]]+1
    require(((hit > 0).sum(), shortest.sum()) == (report["play"]["solved"], report["play"]["shortest"]),
            "Planner totals disagree")
    data["shortest"] = shortest
    # An arrival is a claim about the sampled plan, even if subsequent
    # replanning never executes the rest of that plan. Check it separately.
    ids = np.flatnonzero((data["arrival"] > 0) & (state["truth"] > 0))
    dest = ids.copy()
    for k, direction in enumerate(data["plan"].T, 1):
        active = data["arrival"][ids] >= k
        dest[active] = state["next"][dest[active], direction[ids[active]]]
    false = data["false"] = np.zeros(len(state["truth"]), bool)
    false[ids] = state["truth"][dest] != 0
    require((len(ids), false.sum()) == (report["claims"]["claimed"], report["claims"]["false"]),
            "Arrival claim counts disagree")
    return data


def cases(one, four):
    """Keep both directions of change when available, never duplicate a maze."""
    old, new = one["hit"], four["hit"]
    before, after = one["shortest"], four["shortest"]
    false = (four["false"][four["played"][:, :-1]] & (four["actions"] >= 0) & (four["actions"] < 4)).any(1)
    masks = (("Only 4-step solves", (old == 0) & (new > 0)),
             ("Only 1-step solves", (old > 0) & (new == 0)),
             ("Only 4-step shortest", ~before & after & (old > 0)),
             ("Only 1-step shortest", before & ~after & (new > 0)),
             ("False 4-step arrival", false),
             ("Both time out", (old == 0) & (new == 0)),
             ("Both shortest", before & after),
             ("Different moves", (one["actions"] != four["actions"]).any(1)),
             ("Both solve", (old > 0) & (new > 0)))
    selected = {}
    for label, mask in masks:
        for i in np.flatnonzero(mask):
            if i not in selected:
                selected[int(i)] = label
                break
        if len(selected) == 5:
            break
    for i in range(len(old)):
        if len(selected) >= 3:
            break
        selected.setdefault(i, "Same starting board")
    return selected


def real(state, data, lights, i, t, horizon):
    hit = int(data["hit"][i])
    k = min(t, hit-1) if hit else t
    old, new = data["played"][i, k:k+2]
    action = int(data["actions"][i, k])
    require(min(old, new, action) >= 0, "Tried to display padding")
    if action == 4:
        require(old == new and state["truth"][old] == 0 and hit == k+1, "Bad click")
        detail = f"Clicked at {hit}"
    else:
        require(action == data["plan"][old, 0] and new == state["next"][old, action],
                "Played direction differs from plan")
        status = "blocked" if old == new else f'{state["truth"][new]} left'
        detail = f"{WORDS[action]} · {status}"
        if k == 31:
            detail += " · timeout"
    return maze.frame(state["states"][new], action, lights[i, k]), f"{horizon}-step · {detail}"


def example(state, runs, lamps, i, label):
    old, new = runs
    start = new["played"][i, 0]
    minimum = int(state["truth"][start])+1
    end = int(new["hit"][i]) or 32
    last = end-2 if new["hit"][i] else 31
    require(last >= 0, "No opening movement")
    decoded = boards(new["pixels"][i])
    changes = np.flatnonzero(old["actions"][i] != new["actions"][i])
    comparison = f"First different action at {changes[0]+1}." if len(changes) else "Identical moves."
    description = f"Minimum including Click is {minimum}. {comparison} Finished routes freeze on the click."
    rows = []
    for t in range(32):
        panels, captions = map(list, zip(*(real(state, run, lamps, i, t, h)
                                          for run, h in zip(runs, (1, 4), strict=True))))
        # This panel always uses a saved movement forecast. After Click the
        # final such forecast is held and explicitly labelled as historical.
        k = min(t, last)
        source, dest = new["played"][i, k:k+2]
        panels.append(new["pixels"][i, k])
        correct = np.array_equal(decoded[k], state["states"][dest])
        name = "Last dream" if t > last else "4-step dream"
        captions.append(name+" · "+("Exact board" if correct else "Board error"))
        if t > last:
            note = f"4-step planner clicked at {end}. Its last movement forecast is from step {last+1}."
        else:
            commands = " ".join(WORDS[a] for a in new["plan"][source])
            arrival = int(new["arrival"][source])
            claim = "No arrival claim"
            if arrival:
                status = "false" if new["false"][source] else "confirmed"
                claim = f"Arrival at move {arrival} · {status} on replay"
            note = f"4-step plan · {commands} · {claim}"
        rows.append((panels, captions, note))
    return f"Maze {i+1} · {label}", description, rows


def gallery(out, report, number=475):
    with np.load(out/"state.npz", allow_pickle=False) as f:
        state = {k: f[k] for k in ("starts", "states", "truth", "next")}
    probe = probes()
    np.testing.assert_array_equal(probe["starts"], state["starts"])
    runs = [read(out/f"{key}.npz", state, report[key]) for key in ARMS]
    examples = [example(state, runs, probe["lights"], i, label) for i, label in cases(*runs).items()]
    metrics = [[label, "  /  ".join(f'{report[key]["play"][field]:,}' for key in ARMS)]
               for field, label in (("solved", "Solved"), ("shortest", "Shortest"), ("stalls", "Stalls"))]
    far = [report[key]["groups"]["far"] for key in ARMS]
    metrics.append(["Optimal choices beyond 4 moves", "  /  ".join(f'{r["optimal"]/r["n"]:.1%}' for r in far)])
    metrics.append(["False arrivals across states",
                    "  /  ".join(f'{report[key]["claims"]["false"]:,}' for key in ARMS)])
    present(out, number, "Does a longer plan improve navigation?",
            f"One-step / four-step planning    ·    {len(state['starts'])} open mazes    ·    32 decisions each",
            metrics, ["The first two boards show real outcomes. The third predicts the next board of the four-step planner.",
                      "Only the first move is executed before replanning. A visible target overlap triggers Click.",
                      "Arrival claims are checked by replaying the planned directions offline."], examples)
