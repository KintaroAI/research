"""Task 00462. Matched frozen games, paired forecast scores and one frozen play stream."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from correction_model import check_base
from cursor_world import COMMANDS
import eight
import eight_eval as probe
import eight_live
from eightlong_train import CHECKS as TICKS, PARENT
from folio_eval import archive
from priming_audit import require
from ratecontrol_check import manifest, verified
from salience import WIDTH
from stream_live import save


def parent_file(parent, key):
    return verified(parent, manifest(parent, PARENT), key)


def weights(out, parent, tick):
    require(tick in TICKS, "Unknown checkpoint")
    key = f"demo/weights/{tick}.npy"
    path = parent_file(parent, key) if tick == TICKS[0] else out/key
    w = np.load(path, allow_pickle=False)
    require(w.dtype == np.float32 and w.shape == (WIDTH,) and np.isfinite(w).all(), "Bad predictor weights")
    return w


def compare_control(parent, rows):
    """Require identical trajectories, histories and forecasts on every original test."""
    saved = probe.load(parent_file(parent, "eval/demo_100000.npz"))
    require(set(rows) == set(saved) | {"detour_forecast"}, "Unexpected probe fields")
    for k, a in saved.items():
        np.testing.assert_array_equal(rows[k], a, strict=True, err_msg=f"100k control mismatch in {k}")


def games(data, history, predict):
    """Keep vm445's row order and archive the opening detour forecasts as well."""
    rows = probe.rollout(data["starts"], history.copy(), data["lights"], predict,
                         probed=np.arange(len(history)))
    rows["detour_forecast"] = rows["forecast"][probe.DETOUR]
    for key in ("forecast", "predicted", "decoded"):
        rows[key] = rows[key][probe.PROBED]
    return rows


@torch.inference_mode()
def evaluate(out, parent, vision, tick=None):
    torch.use_deterministic_algorithms(True)
    dest = out/"eval"
    dest.mkdir(exist_ok=True, parents=True)
    codec, net = eight.initial(vision, "cuda")
    fixed = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    require(not any(m.training or any(p.requires_grad for p in m.parameters()) for m in (codec, net)),
            "Expected frozen evaluation")
    data = probe.load(parent_file(parent, "eval/probes.npz"))
    history = probe.initial_history(data)

    def predict(images):
        return np.concatenate([eight.forecast(codec, net, x.cuda()).cpu().numpy()
                               for x in torch.from_numpy(images).split(64)])

    for t in TICKS if tick is None else (tick,):
        w = weights(out, parent, t)
        vector_to_parameters(torch.from_numpy(w).cuda(), net.parameters())
        rows = games(data, history, predict)
        check_base(codec, fixed)
        np.testing.assert_array_equal(parameters_to_vector(net.parameters()).cpu().numpy(), w, strict=True)
        rows["weights_sha256"] = np.array(hashlib.sha256(w).hexdigest())
        if t == TICKS[0]:
            compare_control(parent, rows)
        save(dest/f"demo_{t}.npz", rows)
        counts = probe.score(data, rows)
        print(t, "frozen clicks", {k: v["clicks"] for k, v in counts.items()},
              "warm board prefixes", counts["warm"]["horizons"]["prefix"], flush=True)


def changes(old, new, eligible):
    """Each eligible start belongs to exactly one cell, separately at each horizon."""
    require(old.shape == new.shape == eligible.shape, "Unmatched paired scores")
    groups = dict(both=old & new, rescued=~old & new, lost=old & ~new, neither=~old & ~new)
    return {name: (mask & eligible).sum(0).tolist() for name, mask in groups.items()}


def paired(data, control, current):
    np.testing.assert_array_equal(current["starts"], control["starts"], strict=True)
    clean = np.cumsum(data["teacher"] == 4, axis=1) == 0
    results = {}
    for key, group in probe.GROUPS.items():
        won = [r["hit"][group] > 0 for r in (control, current)]
        counts = results[key] = dict(clicks=changes(*won, np.ones_like(won[0])))
        if key == "detour":
            continue
        rows = slice(0, 180) if key == "clear" else slice(180, 360)
        command = [r["predicted"][rows] == data["teacher"] for r in (control, current)]
        board = [(r["decoded"][rows] == data["future"]).all(-1) for r in (control, current)]
        exact = [np.logical_and.accumulate(x, axis=1) for x in board]
        joint = [np.logical_and.accumulate(c & b, axis=1) for c, b in zip(command, board, strict=True)]
        counts.update(first=changes(command[0][:, 0], command[1][:, 0], np.ones(len(clean), bool)),
                      exact=changes(*board, clean), prefix=changes(*exact, clean),
                      joint_prefix=changes(*joint, clean))
    return results


def criteria(warm):
    h = warm["horizons"]
    return dict(warm_clicks=warm["clicks"] >= 145, first_board_gain=h["exact"][0] > 29,
                second_prefix_gain=h["prefix"][1] > 4, joint_prefix_gain=h["joint_prefix"][1] > 4)


def frozen_scores(out, parent):
    data = probe.load(parent_file(parent, "eval/probes.npz"))
    previous = json.loads(parent_file(parent, "eval/summary.json").read_text())
    summary = dict(ceiling=previous["ceiling"], copy=previous["copy"], demo={}, paired={},
                   criteria={}, detour_own={})
    dest = out/"eval"
    control = probe.load(dest/"demo_100000.npz")
    compare_control(parent, control)
    for t in TICKS:
        key = str(t)
        rows = control if t == TICKS[0] else probe.load(dest/f"demo_{t}.npz")
        digest = hashlib.sha256(weights(out, parent, t)).hexdigest()
        require(str(rows["weights_sha256"]) == digest, "Checkpoint changed after evaluation")
        np.testing.assert_array_equal(rows["starts"], data["starts"], strict=True)
        np.testing.assert_array_equal(eight.actions(rows["forecast"]), rows["predicted"], strict=True)
        np.testing.assert_array_equal(probe.decode(rows["forecast"]), rows["decoded"], strict=True)
        np.testing.assert_array_equal(rows["predicted"][:, 0], rows["actions"][probe.PROBED, 0], strict=True)
        detour = rows["detour_forecast"]
        proposed = eight.actions(detour)
        np.testing.assert_array_equal(proposed[:, 0], rows["actions"][probe.DETOUR, 0], strict=True)
        actual = probe.simulation(data["starts"][probe.DETOUR], proposed)
        summary["detour_own"][key] = probe.horizon(probe.decode(detour), actual)
        counts = summary["demo"][key] = probe.score(data, rows)
        if t == TICKS[0]:
            require(counts == previous["demo"][key], "Control scores changed since vm445")
        summary["paired"][key] = paired(data, control, rows)
        summary["criteria"][key] = criteria(counts["warm"])
        print(t, "warm clicks", counts["warm"]["clicks"], "exact boards",
              counts["warm"]["horizons"]["exact"], "criteria", summary["criteria"][key], flush=True)
    archive(dest/"summary.json", summary, False)


def longest(actions, offset=0):
    """Earliest longest run, inclusive one-based ticks, including across target changes."""
    require(len(actions) > 0 and ((actions >= 0) & (actions < 5)).all(), "Missing or invalid choices")
    endpoints = np.r_[0, np.flatnonzero(actions[1:] != actions[:-1])+1, len(actions)]
    first = int(np.diff(endpoints).argmax())
    a, b = map(int, endpoints[first:first+2])
    return dict(command=COMMANDS[actions[a]], start=offset+a+1, end=offset+b, length=b-a)


def details(data, scores):
    """Enrich vm445 counts with false clicks and repeated commands in fixed time intervals."""
    def stats(base, start):
        section = slice(start, start+base["ticks"])
        a, hit = data["actions"][section], data["hit"][section]
        require(len(a) == base["ticks"] and int(hit.sum()) == base["clicks"]
                and int((a == 4).sum()) == base["commands"]["C"], "Live counts disagree")
        contact = np.flatnonzero(hit)
        still = data["before"][section, 0] == data["after"][section, 0]
        return dict(base, misses=int(((a == 4) & ~hit).sum()), still_cursor=int(still.sum()),
                    last_hit=start+int(contact[-1])+1 if len(contact) else 0,
                    longest=longest(a, start))

    result = stats(scores, 0)
    result["by_1000"] = [stats(row, row["through_tick"]-row["ticks"]) for row in scores["by_1000"]]
    return result


def live_scores(out, parent):
    folder = out/"play"
    data = probe.load(folder/"stream.npz")
    frames = np.load(folder/"forecasts.npy", mmap_mode="r", allow_pickle=False)
    require(len(frames) == eight.SAVES["play"][-1], "Incomplete autonomous stream")
    active = details(data, eight_live.score(data, frames))
    # Only the archived vm445 results and its true command stream enter this comparison.
    history = probe.load(parent_file(parent, "play/stream.npz"))
    old = json.loads(parent_file(parent, "play/issued.json").read_text())
    active["historical"] = details(history, old)
    archive(folder/"issued.json", active, False)
    for label, result in (("vm445", active["historical"]), ("vm447", active)):
        print(label, "clicks", result["clicks"], "last 1,000", result["by_1000"][-1]["clicks"],
              "last hit", result["last_hit"], "longest command run", result["longest"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--vision", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tick", type=int, choices=TICKS)
    mode.add_argument("--scores", action="store_true")
    args = parser.parse_args()
    if args.scores:
        frozen_scores(args.out, args.parent)
        live_scores(args.out, args.parent)
    else:
        require(args.vision is not None, "Pass --vision for vm444 Moving")
        evaluate(args.out, args.parent, args.vision, args.tick)
