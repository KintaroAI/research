"""Tasks 00423–00425. Frozen cursor play, independent pixel replay and decisions."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from command_schedule import PRACTICE, SCHEDULE
import cursor_check as check
import cursor_eval as play
import cursor_scores as metrics
import cursor_world as world
from folio_eval import archive
from priming_audit import require
from stream_live import save


def wait(folder, tick):
    """Only the state marker, atomically published after the weights, releases this step."""
    path = folder/f"state_{tick}.json"
    deadline = time.monotonic()+3500
    while not path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Still waiting for {path}")
        time.sleep(1)


@torch.inference_mode()
def evaluate(number, out, vision, arm=None, follow=False):
    torch.use_deterministic_algorithms(True)
    codec, net = play.initial(vision, "cuda")
    require(not codec.training and not net.training and
            not any(p.requires_grad for model in (codec, net) for p in model.parameters()),
            "Cursor policy must be frozen")
    starts = play.trials()
    schedule = SCHEDULE[number]
    for name in (schedule if arm is None else [arm]):
        folder = out/name
        for t in schedule[name]:
            if follow:
                wait(folder, t)
            weights = play.vector(folder, t)
            torch.nn.utils.vector_to_parameters(torch.from_numpy(weights).cuda(), net.parameters())
            data = play.rollout(starts, lambda x: play.predict(codec, net, x, "cuda"))
            (folder/"forecasts").mkdir(exist_ok=True)
            save(folder/"forecasts"/f"{t}.npz", data)
            row = dict(tick=t, sha256=hashlib.sha256(weights).hexdigest(), **play.scores(data))
            archive(folder/f"test_{t}.json", row, False)
            print(name, t, "held", row["held"], "seen", row["seen"], "click", row["click"],
                  flush=True)


def exposure(number, out):
    """Verify both demonstration streams, including states spawned at click boundaries."""
    starts, legal = check.trials()
    check.check_layouts(starts)
    splits = world.splits()
    require(np.array_equal(starts, play.trials()), "Different evaluation boards")
    result = {}
    recovery = 500 if number == 408 else 12000
    with np.load(out/"demos.npz", allow_pickle=False) as demos:
        for key, size, seed in (("teach", 100000, 42202), ("return", recovery, 42203)):
            data = check.array(demos[key], (size, 4), np.uint8, key)
            frequencies = check.demonstration(data, seed, starts, legal)
            measured = metrics.exposure(data, splits)
            require(measured["seen"] == np.count_nonzero(frequencies) and
                    measured["total"] == frequencies.sum(), "Different training exposure")
            result[key] = measured
    require(result["teach"]["seen"] == 180, "Missing familiar pairs")
    return result


def recount(folder, tick, starts, images):
    """Use the independent renderer, integer command rule and simulator from vm-00407."""
    state = json.loads((folder/f"state_{tick}.json").read_text())
    vector = np.load(folder/"weights"/f"{tick}.npy", mmap_mode="r", allow_pickle=False)
    check.array(vector, (2699200,), np.float32, "predictor")
    digest = hashlib.sha256(vector).hexdigest()
    require(state["tick"] == state["steps"] == tick and state["sha256"] == digest and
            np.isfinite(vector).all(), f"Invalid weights at {tick}")
    with np.load(folder/"forecasts"/f"{tick}.npz", allow_pickle=False) as f:
        row = dict(tick=tick, sha256=digest, **check.recount(dict(f), starts, images))
    require(row == json.loads((folder/f"test_{tick}.json").read_text()),
            f"Different scores for {folder.name} at {tick}")
    return row


def verify(number, out):
    print("Demonstrations", exposure(number, out), flush=True)
    starts, _ = check.trials()
    images = check.render()
    for name, ticks in SCHEDULE[number].items():
        folder = out/name
        require({p.name for p in (folder/"forecasts").glob("*.npz")} ==
                {f"{t}.npz" for t in ticks} and
                {p.name for p in folder.glob("test_*.json")} == {f"test_{t}.json" for t in ticks},
                f"Different cursor test schedule for {name}")
        for t in ticks:
            row = recount(folder, t, starts, images)
            print(name, t, "matched 396 trajectories, held first and second",
                  row["held"]["hit"], row["held"]["second"], flush=True)


def tiles(glyphs):
    """Individual first-action tiles are diagnostic only. Ties count as neither category."""
    x = glyphs.reshape(-1, 256).astype(np.float64)
    templates = check.TEMPLATES
    distance = (x*x).sum(1)[:, None]+(templates*templates).sum(1)-2*x@templates.T
    answer = distance.argmin(1)
    best = distance.min(1)
    unique = (distance == best[:, None]).sum(1) == 1
    allowed = np.isin(answer, [check.ALPHABET.index(c) for c in world.COMMANDS])
    clear = unique & allowed & (25*best <= 256*203**2)
    blank = int((unique & (answer == len(templates)-1)).sum())
    require(blank == metrics.blank_tiles(glyphs), "Different blank template count")
    return dict(blank_tiles=blank, clear_tiles=int(clear.sum()))


def diagnostics(data, held):
    diag = metrics.breakdown(data)
    diag.update(tiles(data["glyphs"][:180, 0]))
    require(sum(item["hit"] for item in diag["by_distance"].values()) == held["hit"]
            and diag["first"]["?"] + held["readable"] == 180
            and diag["two_optimal"] <= held["second"]
            and 3*held["readable"] <= diag["clear_tiles"] <= 720-diag["blank_tiles"],
            "Inconsistent first-step or click diagnostics")
    return diag


def decisions(number, arm, scores):
    """Absolute ticks identify saved weights. Crossing times count updates within a phase."""
    ticks = SCHEDULE[number][arm]
    hits = {t: scores[str(t)]["held"]["hit"] for t in ticks}
    require(all(scores[str(t)]["held"]["n"] == 180 and 0 <= hits[t] <= 180 for t in ticks),
            "Incomplete held-out results")
    if number == 408:
        fall = next((t-100000 for t in ticks if hits[t] < 144), None)
        return dict(first_below_80_at=fall)
    if number == 409:
        def first(count):
            return next((t-ticks[0] for t in ticks if hits[t] >= count), None)
        return dict(eighty_at=first(144), within_five_at=first(171))

    taught, away = hits[100000], hits[300000]
    acquired = taught >= 144 and taught-hits[0] >= 54
    retained = away >= 144 and taught-away <= 18 if acquired else None
    delay = None
    if acquired:
        delay = next((k for k in PRACTICE if taught-hits[300000+k] <= 9), None)
    return dict(acquired=acquired, retained=retained, loss_points=100*(taught-away)/180,
                within_five_at=delay,
                familiar_gap=100*(scores["100000"]["seen"]["hit"]-taught)/180)


def summarize(number, out):
    result = dict(number=number, exposure=exposure(number, out), arms={})
    starts = play.trials()
    for name, ticks in SCHEDULE[number].items():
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
        verdict = decisions(number, name, scores)
        result["arms"][name] = dict(scores=scores, diagnostics=details, decisions=verdict)
        print(name, verdict, flush=True)
    archive(out/"summary.json", result, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("eval", "check", "scores"))
    parser.add_argument("--number", type=int, choices=SCHEDULE, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vision", type=Path)
    parser.add_argument("--arm")
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    if (args.arm is not None or args.follow) and (args.number != 410 or args.mode != "eval"):
        parser.error("--arm and --follow are for vm-00410 evaluation only")
    if args.arm is not None and args.arm not in SCHEDULE[args.number]:
        parser.error("Unknown arm")
    if args.mode == "eval":
        if args.vision is None:
            parser.error("Evaluation requires --vision")
        evaluate(args.number, args.out, args.vision, args.arm, args.follow)
    else:
        if args.vision is not None:
            parser.error("--vision applies only to evaluation")
        (verify if args.mode == "check" else summarize)(args.number, args.out)
