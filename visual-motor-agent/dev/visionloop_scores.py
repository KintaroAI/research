"""Task 00453. Read the original board and command at each pass through frozen vision."""
import argparse
from pathlib import Path

import numpy as np

import boardvision_scores as vision
from cursor_check import array, require
from folio_eval import archive

SAVES = (1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 999, 1000)
COUNTS = ("exact_frames", "cursor_frames", "goal_frames", "block_frames", "tied_frames")
FLAGS = ("command_correct", "false_positive", "lit_below_threshold", "two_cycle")
SUMS = ("pixel_error", "board_error", "change", "board_change")
FULL, BOARD = 4*64*64, 4*48*48


def validate(trace, lit, steps=1000):
    require(set(trace) == set(COUNTS+FLAGS+SUMS), "Unexpected trace fields")
    for k, v in trace.items():
        dtype = np.uint8 if k in COUNTS else bool if k in FLAGS else np.int32
        array(v, (steps, len(lit)), dtype, k)
        if k in COUNTS:
            require(v.max() <= 4, "Too many frames")
        if k in SUMS:
            pixels = BOARD if k.startswith("board") else FULL
            require(0 <= v.min() and v.max() <= pixels*255, "Invalid intensity difference")
    require(not trace["two_cycle"][0].any() and
            not (trace["two_cycle"] & (trace["change"] == 0)).any(), "Invalid period two")
    require(not ((trace["command_correct"] | trace["lit_below_threshold"]) & ~lit).any()
            and not (trace["false_positive"] & lit).any(), "Mismatched command group")
    for whole, board in (("pixel_error", "board_error"), ("change", "board_change")):
        require((trace[whole] >= trace[board]).all(), "Board error exceeds total")


def history(correct):
    """The time axis begins at pass 1. A recovery includes initial errors later corrected."""
    first, last = correct[0], correct[-1]
    always = correct.all(0)
    counts = correct.sum(1)
    errors = np.flatnonzero(counts != len(first))
    return dict(initial=int(first.sum()), endpoint=int(last.sum()), uninterrupted=int(always.sum()),
                ever_wrong=int((~always).sum()), retained=int((first & last).sum()),
                lost=int((first & ~last).sum()), gained=int((~first & last).sum()),
                recovered=int((~always & last).sum()), ever_lost=int((first & ~always).sum()),
                first_error=int(errors[0])+1 if errors.size else None,
                worst_pass=int(counts.argmin())+1, worst_correct=int(counts.min()))


def cohorts(trace, lit):
    board = trace["exact_frames"] == 4
    command = np.where(lit, trace["command_correct"], ~trace["false_positive"])
    return dict(board=board, command=command, joint=board & command,
                joint_strict=board & command & ~trace["lit_below_threshold"],
                pixels=trace["pixel_error"] == 0, board_pixels=trace["board_error"] == 0,
                **{k: trace[k+"_frames"] == 4 for k in ("cursor", "goal", "block")})


def drift(frames, first):
    base = first.astype(np.int16)
    delta = frames-base
    board = delta[..., 16:, 8:56]
    edges, error = vision.edges(base[..., 16:, 8:56], board)
    return dict(full=np.abs(delta).sum((1, 2, 3)), board=np.abs(board).sum((1, 2, 3)),
                edges=edges, edge_error=error)


def checkpoint(frames, first, target, starts, actions, groups, trace, truth, step):
    # Pool vm437's exact per-clip counts over each requested subset.
    pieces, differences = [], []
    for i in range(0, len(frames), 64):
        s = slice(i, i+64)
        pieces.append(vision.measure(frames[s], target[s], starts[s], actions[s]))
        differences.append(drift(frames[s], first[s]))

    def collect(parts):
        return {k: np.concatenate([v[k] for v in parts]) for k in parts[0]}

    per, delta = collect(pieces), collect(differences)
    end = step-1
    for k in COUNTS+FLAGS[:-1]+SUMS[:2]:
        require(np.array_equal(per[k], trace[k][end]), f"Trace mismatch in {k} at {step}")

    def subset(mask):
        row = vision.summarize(per, mask)
        n = row["clips"]
        change = trace["change"][end, mask]
        board_change = trace["board_change"][end, mask]
        cycle = trace["two_cycle"][end, mask]
        correct = truth["board"][end, mask]
        edges = int(delta["edges"][mask].sum())
        row.update(change_mae=int(change.sum())/(n*FULL), board_change_mae=int(board_change.sum())/(n*BOARD),
                   drift_mae=int(delta["full"][mask].sum())/(n*FULL),
                   board_drift_mae=int(delta["board"][mask].sum())/(n*BOARD),
                   edge_drift_mae=int(delta["edge_error"][mask].sum())/edges if edges else None,
                   same_first=int((delta["full"][mask] == 0).sum()),
                   board_same_first=int((delta["board"][mask] == 0).sum()),
                   fixed=int((change == 0).sum()), board_fixed=int((board_change == 0).sum()),
                   fixed_correct=int(((change == 0) & correct).sum()),
                   two_cycle=int(cycle.sum()), two_cycle_correct=int((cycle & correct).sum()),
                   history={k: history(v[:step, mask]) for k, v in truth.items()})
        return row

    lit = actions != b"?"
    row = subset(np.ones(len(actions), bool))
    row["groups"] = {k: subset(groups == k.encode()) for k in vision.GROUPS}
    row["by_light"] = {"lit": subset(lit), "unlit": subset(~lit)}
    return row


def decision(row):
    def retained(group, cohort):
        h = group["history"][cohort]
        return h["initial"] > 0 and h["retained"]*100 >= h["initial"]*99

    checks = dict(boards=retained(row, "board"), commands=retained(row["by_light"]["lit"], "command"),
                  unlit=row["false_positive"]*100 <= row["unlit"])
    return dict(stable=all(checks.values()), **checks)


def images(path):
    with np.load(path, allow_pickle=False) as data:
        return array(data["frames"], (1224, 4, 64, 64), np.uint8, str(path))


def run(out, parent):
    inputs, arms, decisions = {}, {}, {}
    with np.load(parent/"samples.npz", allow_pickle=False) as samples:
        target, starts, actions, groups = (samples[k] for k in ("target", "starts", "actions", "group"))
        for sigma in ("0", "50"):
            lit = actions != b"?"
            inputs[sigma] = vision.score(samples["input_"+sigma], target, starts, actions, groups)
            first = images(parent/f"recon/Denoise_20000_{sigma}.npz")
            with np.load(out/f"trace_{sigma}.npz", allow_pickle=False) as data:
                trace = dict(data)
            validate(trace, lit)
            truth = cohorts(trace, lit)
            rows = arms[sigma] = {}
            for step in SAVES:
                frames = images(out/f"frames/{sigma}_{step}.npz")
                if step == 1:
                    require(np.array_equal(first, frames), "Pass one differs from vm437")
                row = rows[str(step)] = checkpoint(frames, first, target, starts, actions, groups,
                                                   trace, truth, step)
                print(sigma, step, "boards", row["exact_clips"], "uninterrupted",
                      row["history"]["board"]["uninterrupted"], "fixed", row["fixed"],
                      "two-cycle", row["two_cycle"], flush=True)
            decisions[sigma] = decision(rows["1000"])
    archive(out/"summary.json", dict(number=438, threshold=vision.THRESHOLD, inputs=inputs,
                                     arms=arms, decision=decisions), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    run(**vars(parser.parse_args()))
