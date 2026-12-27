"""Task 00495. Compare both command adapters on identical open boards and lamp cues."""
import numpy as np

import navequal_gallery as prior
from navprobe import present
from navswitch_gallery import COMMANDS, MODES, TIMES, cell


def load(out, scores):
    starts, truth, conflict, samples = prior.read(out, scores)
    with np.load(out/"training.npz", allow_pickle=False) as f:
        matrices = f["matrices"]
    for t in TIMES:
        for j, mode in enumerate(MODES):
            item = samples[t, mode]
            item["scores"] = matrices[t, j]
            np.testing.assert_array_equal(item["scores"].argmax(1), item["mapping"])
    return starts, truth, conflict, samples


def example(i, command, mode, starts, truth, runs):
    """Show the same external command in the real simulator and both frozen-model forecasts."""
    start, target = starts[i], truth[mode][i, command]
    real = prior.render(target, mode)
    name = COMMANDS[command]
    lamps = " and ".join(COMMANDS[a] for a in prior.CUES[mode])
    expected = prior.CORRECT[mode][command]
    label = f"{mode} · Maze {i+1} · {name}"
    description = (f"{lamps} are lit. For {name}, the predictor should receive {COMMANDS[expected]}. "
                   "Margin is the correct command score minus the best other score.")
    rows = []
    for t in TIMES:
        frames = [real]
        captions = [f"Real {mode} · {name} · {cell(start[0])} → {cell(target[0])}"]
        narration = [f"{t:,} B updates"]
        for title, run in zip(("Uncentered", "Centered"), runs, strict=True):
            q = run[t, mode]
            frames.append(q["frames"][i, command])
            status = "Exact" if q["exact"][i, command] else "Wrong"
            captions.append(f'{title} · Cursor {cell(q["cursor"][i, command])} · {status}')
            scores = q["scores"][command].astype(np.float64)
            margin = scores[expected]-np.delete(scores, expected).max()
            sent = COMMANDS[q["mapping"][command]]
            narration.append(f"{title} sends {sent} (margin {margin:+.3f})")
        rows.append((frames, captions, " · ".join(narration)))
    return label, description, rows


def gallery(out, report, equal):
    starts, truth, conflict, current = load(out, report)
    old = dict(movement=report["prior_movement"], ceiling=report["ceiling"])
    old_starts, old_truth, old_conflict, previous = load(equal, old)
    np.testing.assert_array_equal(starts, old_starts)
    np.testing.assert_array_equal(conflict, old_conflict)
    for m in MODES:
        np.testing.assert_array_equal(truth[m], old_truth[m])
    # Use the same openings as vm479, without consulting the new outcomes.
    selected = prior.select(starts, truth, conflict, previous)
    examples = [example(i, a, mode, starts, truth, (previous, current))
                for i, a in selected.items() for mode in MODES]
    n = report["ceiling"]["n"]

    def scores(q):
        return "  /  ".join(f"{v/n:.2%}" for v in (q["A"]["conflict"], q["B"]["conflict"], q["both"]))

    metrics = [["Correct mapping supplied", scores(report["ceiling"])],
               ["Shared start", scores(report["movement"]["start"])],
               ["Uncentered · 2,000 updates", scores(report["prior_movement"]["step2000"])],
               ["Centered · 500 updates", scores(report["movement"]["step500"])],
               ["Centered · 2,000 updates", scores(report["movement"]["step2000"])]]
    plans = [f'{report[key]["A"]["solved"]} / {report[key]["B"]["solved"]}'
             for key in ("reference_plans", "prior_plans", "plans")]
    present(out, 480, "Can subtracting mean brightness preserve both rules?",
            f"Exact boards on {n:,} conflicting commands    ·    Original A  /  Reversed B  /  Both",
            metrics, ["Both counts cases predicted correctly in both modes for the same position and command.",
                      "The adapter subtracts the mean of all five lamps. Vision sees the original pixels. Training uses only B.",
                      "A lights Up and Down. B lights Left and Right. Positive margins favor the correct internal command.",
                      f"Planner solves out of {len(starts)} (A / B)    ·    Reference {plans[0]}    ·    "
                      f"Uncentered {plans[1]}    ·    Centered {plans[2]}"], examples)
