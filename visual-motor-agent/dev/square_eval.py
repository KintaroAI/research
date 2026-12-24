"""Task 00426. Frozen square-command cursor tests and matched acquisition decisions."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import command_eval
import cursor_eval as play
import cursor_scores
import cursor_world
from folio_eval import archive
from priming_audit import require
import square_check
import square_world as world
from stream_live import save


def feedback(n):
    """Index by original trial ID and absolute decision, independent of all other paths."""
    return world.lights(n*24, world.TEST_SEED).reshape(n, 24, 4, 8, 8)


def rollout(starts, predict, light, examples=play.EXAMPLES):
    """Two consecutive 12-action budgets, or one action on a click-ready board."""
    n = len(starts)
    steps = 2*play.LIMIT
    examples = np.asarray(examples, dtype=np.int16)
    require(starts.shape == (n, 3) and starts.dtype == np.int16 and
            ((starts[:, :2] >= 0) & (starts[:, :2] < 36)).all() and
            ((starts[:, 2] >= -1) & (starts[:, 2] < 36)).all() and
            (starts[:, 1] != starts[:, 2]).all() and
            np.array_equal(starts[:, 0] == starts[:, 1], starts[:, 2] == -1),
            "Invalid cursor starts")
    require(light.shape == (n, steps, 4, 8, 8) and light.dtype == np.uint8,
            "Invalid feedback schedule")
    require(examples.ndim == 1 and ((0 <= examples) & (examples < n)).all() and
            len(np.unique(examples)) == len(examples), "Invalid example indices")
    boards = np.full((n, steps+1, 2), -1, np.int16)
    boards[:, 0] = starts[:, :2]
    history = np.repeat(world.boards()[starts[:, 0], starts[:, 1], None], 24, axis=1)
    actions = np.full((n, steps), b"", "S1")
    squares = np.zeros((n, steps, 4, 5, 8, 8), np.uint8)
    forecasts = np.zeros((len(examples), steps, 8, 64, 64), np.uint8)
    hit = np.zeros((n, 2), np.int16)
    # Deadlines are absolute, one-based and inclusive. A tie still spends a decision.
    deadline = np.where(starts[:, 2] == -1, 1, play.LIMIT)
    digest = hashlib.sha256()
    for step in range(steps):
        rows = np.flatnonzero(deadline > step)
        if not len(rows):
            break
        inputs = np.ascontiguousarray(history[rows])
        digest.update(inputs)
        frames = predict(inputs)
        require(frames.shape == (len(rows), 8, 64, 64) and frames.dtype == np.uint8,
                "Invalid square forecast")
        patches = world.extract(frames)
        squares[rows, step] = patches
        selected = deadline[examples] > step
        forecasts[selected, step] = frames[np.searchsorted(rows, examples[selected])]
        commands = world.read(patches)
        actions[rows, step] = commands
        for i, row in enumerate(rows):
            action = str(commands[i])
            cursor, target = map(int, boards[row, step])
            after = cursor_world.move(cursor, action)
            goal = target
            if action == "C" and cursor == target:
                leg = int(hit[row, 0] != 0)
                hit[row, leg] = step+1
                if leg == 0 and starts[row, 2] != -1:
                    goal = int(starts[row, 2])
                    deadline[row] = step+1+play.LIMIT
                else:
                    deadline[row] = step+1
            boards[row, step+1] = after, goal
            if step+1 < deadline[row]:
                history[row, :16] = inputs[i, 8:]
                history[row, 16:20] = world.signal(cursor, target, action, light[row, step])
                history[row, 20:] = world.draw(after, goal)
    require(np.array_equal((actions != b"").sum(1), deadline), "Incomplete square trials")
    return dict(starts=starts, boards=boards, actions=actions, hit=hit, squares=squares,
                examples=examples, forecasts=forecasts, history_sha256=np.array(digest.hexdigest()))


@torch.inference_mode()
def evaluate(out, vision, arm=None, follow=False):
    torch.use_deterministic_algorithms(True)
    codec, net = play.initial(vision, "cuda")
    require(not codec.training and not net.training and
            not any(p.requires_grad for model in (codec, net) for p in model.parameters()),
            "Cursor policy must be frozen")
    starts = play.trials()
    light = feedback(len(starts))
    for name in (world.SCHEDULE if arm is None else [arm]):
        folder = out/name
        for t in world.SCHEDULE[name]:
            if follow:
                command_eval.wait(folder, t)
            weights = play.vector(folder, t)
            torch.nn.utils.vector_to_parameters(torch.from_numpy(weights).cuda(), net.parameters())
            data = rollout(starts, lambda x: play.predict(codec, net, x, "cuda"), light)
            (folder/"forecasts").mkdir(exist_ok=True)
            save(folder/"forecasts"/f"{t}.npz", data)
            row = dict(tick=t, sha256=hashlib.sha256(weights).hexdigest(), **play.scores(data))
            archive(folder/f"test_{t}.json", row, False)
            print(name, t, "held", row["held"], "seen", row["seen"], "click", row["click"],
                  flush=True)


def diagnostics(data, held):
    """Separation is in raw gray levels. The only cause of no action is an exact tie."""
    diag = cursor_scores.breakdown(data)
    totals = data["squares"][:180, 0].sum(axis=(1, 3, 4), dtype=np.int32)
    ranked = np.sort(totals, axis=1)
    gap = ranked[:, -1]-ranked[:, -2]
    actions = data["actions"][:180, :12]
    constant = ((actions[:, 0] != b"?") & (actions == actions[:, :1]).all(1)
                & (data["hit"][:180, 0] == 0))
    diag.update(margin=float(gap.mean()/256), weak=int((gap < 256).sum()),
                ties=int((gap == 0).sum()), constant=int(constant.sum()),
                aligned=cursor_scores.counts(data["actions"][360:, 0]))
    require(diag["ties"] == diag["first"]["?"] == 180-held["readable"] and
            sum(v["hit"] for v in diag["by_distance"].values()) == held["hit"] and
            diag["two_optimal"] <= held["second"] and sum(diag["aligned"].values()) == 36,
            "Inconsistent first commands or clicks")
    return diag


def decisions(arm, scores):
    if arm == "Fresh":
        return command_eval.decisions(408, arm, scores)
    verdict = command_eval.decisions(410, arm, scores)
    if arm == "Ordinary":
        verdict.update(command_eval.decisions(408, "Mixed", scores))
    # The initial period continues to 100k. The return has observations only to 12k.
    for phase, start, end in (("initial", 0, 100000), ("return", 300000, 312000)):
        times = [t for t in world.SCHEDULE[arm] if start <= t <= end]
        crossing = {}
        for key, count in (("eighty_at", 144), ("within_five_at", 171)):
            crossing[key] = next((t-start for t in times if scores[str(t)]["held"]["hit"] >= count),
                                 None)
        verdict[phase] = crossing
    return verdict


def summarize(out):
    result = dict(number=411, exposure=command_eval.exposure(411, out), arms={})
    starts = play.trials()
    for name, ticks in world.SCHEDULE.items():
        folder = out/name
        scores, details = {}, {}
        for t in ticks:
            with np.load(folder/"forecasts"/f"{t}.npz", allow_pickle=False) as f:
                data = dict(f)
            row = json.loads((folder/f"test_{t}.json").read_text())
            require(np.array_equal(data["starts"], starts) and row["tick"] == t and
                    all(row[key] == value for key, value in play.scores(data).items()),
                    f"Changed layouts or counts at {name} {t}")
            scores[str(t)] = row
            details[str(t)] = diagnostics(data, row["held"])
        verdict = decisions(name, scores)
        result["arms"][name] = dict(scores=scores, diagnostics=details, decisions=verdict)
        print(name, verdict, flush=True)
    archive(out/"summary.json", result, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("eval", "check", "scores"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vision", type=Path)
    parser.add_argument("--arm", choices=world.SCHEDULE)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    if args.mode == "eval":
        if args.vision is None:
            parser.error("Evaluation requires --vision")
        evaluate(args.out, args.vision, args.arm, args.follow)
    else:
        if args.vision is not None or args.follow or args.arm is not None:
            parser.error("--vision, --follow and --arm apply only to evaluation")
        (square_check.verify if args.mode == "check" else summarize)(args.out)
