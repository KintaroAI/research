"""Task 00453. Audit repeated image reconstruction using the original held probes and reader."""
import argparse
import json
from pathlib import Path

import numpy as np

import boardvision_scores as scores
import boardvision_verify as prior
from cursor_check import array, require
import printed_train
from ratecontrol_check import exact, manifest, verified

PARENT = "8bcea6dd1060d8249c0a2faf84ef6cd4fde446d6223fe54c57e84d3bf9b5ae02"
SAVES = (1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 999, 1000)
SIGMAS = (0, 50)
COUNTS = ("exact_frames", "cursor_frames", "goal_frames", "block_frames", "tied_frames")
FLAGS = ("command_correct", "false_positive", "lit_below_threshold", "two_cycle")
DISTANCES = ("pixel_error", "board_error", "change", "board_change")


def distance(a, b):
    delta = np.abs(a.astype(np.int16)-b)
    return tuple(x.sum((1, 2, 3), dtype=np.int32) for x in (delta, delta[..., 16:64, 8:56]))


def check_trace(t, target, source, lit):
    """Check even unsaved transitions using integer L1 bounds and deterministic recurrence."""
    shape = len(t["exact_frames"]), len(lit)
    require(set(t) == {*COUNTS, *FLAGS, *DISTANCES}, "Unexpected trace fields")
    for key in COUNTS:
        require(array(t[key], shape, np.uint8, key).max() <= 4, "Invalid frame count")
    for key in FLAGS:
        array(t[key], shape, np.bool_, key)
    for key in DISTANCES:
        require(array(t[key], shape, np.int32, key).min() >= 0, "Negative distance")
    require(not (t["command_correct"] | t["lit_below_threshold"])[:, ~lit].any()
            and not t["false_positive"][:, lit].any(), "Wrong command cohort")
    for key in ("cursor_frames", "goal_frames", "block_frames"):
        require((t["exact_frames"] <= t[key]).all() and (t[key]+t["tied_frames"] <= 4).all(),
                "Impossible object counts")
    pixel, board = distance(target, source)
    for errors, steps, initial, size in (
            (t["pixel_error"], t["change"], pixel, 64*64),
            (t["board_error"], t["board_change"], board, 48*48),
            (t["pixel_error"]-t["board_error"], t["change"]-t["board_change"], pixel-board, 64*64-48*48)):
        require(0 <= errors.min() and 0 <= steps.min() and max(errors.max(), steps.max()) <= size*4*255,
                "Out-of-range region error")
        prev = np.vstack((initial, errors[:-1]))
        require((np.abs(prev-errors) <= steps).all() and (steps <= prev+errors).all()
                and not ((prev+errors+steps) % 2).any(), "Invalid pixel transition")
    fixed, cycle = t["change"] == 0, t["two_cycle"]
    require(not (fixed & cycle).any() and not cycle[0].any(), "Invalid period")
    require(not (fixed[:-1] & ~fixed[1:]).any(), "Left a fixed point")
    require(not (cycle[:-1] & ~cycle[1:]).any(), "Left a two-cycle")
    require((t["change"][1:][cycle[1:]] == t["change"][:-1][cycle[1:]]).all(), "Two-cycle step size")
    for key in (*COUNTS, *FLAGS[:-1], "pixel_error", "board_error"):
        for d, mask in ((1, fixed), (2, cycle)):
            require(not ((t[key][d:] != t[key][:-d]) & mask[d:]).any(), "Readout changed on a repeat")


def history(good):
    first, last = good[0], good[-1]
    bad = (~good).any(0)
    counts = good.sum(1)
    failed = np.flatnonzero(counts < good.shape[1])
    return dict(initial=int(first.sum()), retained=int((first & last).sum()),
                endpoint=int(last.sum()), uninterrupted=int((~bad).sum()), ever_wrong=int(bad.sum()),
                first_error=int(failed[0]+1) if len(failed) else None, worst_pass=int(counts.argmin()+1),
                worst_correct=int(counts.min()),
                lost=int((first & ~last).sum()), gained=int((~first & last).sum()),
                recovered=int((bad & last).sum()), ever_lost=int((first & bad).sum()))


def cohorts(t, lit):
    good = {name: t[field] == 4 for name, field in zip(("board", "cursor", "goal", "block"), COUNTS[:4])}
    good["command"] = np.where(lit, t["command_correct"], ~t["false_positive"])
    good["joint"] = good["command"] & good["board"]
    good["joint_strict"] = good["joint"] & ~t["lit_below_threshold"]
    good["pixels"] = t["pixel_error"] == 0
    good["board_pixels"] = t["board_error"] == 0
    return good


def read(path):
    with np.load(path, allow_pickle=False) as f:
        require(f.files == ["frames"], "Unexpected frame fields")
        return array(f["frames"], prior.SHAPE, np.uint8, "saved images")


def compare(row, expected, name):
    for key, value in expected.items():
        require(row[key] == value, f"{name} {key} differs, expected {value}, got {row[key]}")


def transition(frames, prev, older, steps, board_steps, cycles):
    changed, board = distance(frames, prev)
    exact(steps, changed, "change")
    exact(board_steps, board, "board change")
    if older is not None:
        expected = (frames == older).all((1, 2, 3)) & (changed > 0)
        exact(cycles, expected, "period two")


def check_saved(t, data, frames, first, rows, tick, good):
    i = tick-1
    values = scores.measure(frames, data["target"], data["starts"], data["actions"])
    for key in (*COUNTS, *FLAGS[:3], *DISTANCES[:2]):
        require(np.array_equal(t[key][i], values[key]), f"Trace differs at pass {tick} for {key}")
    full, board = distance(frames, first)
    base = first[..., 16:64, 8:56].astype(np.int16)
    edges, errors = scores.edges(base, frames[..., 16:64, 8:56]-base)
    step = t["change"][i]
    region = t["board_change"][i]
    lit = data["actions"] != b"?"
    row = rows[str(tick)]
    selections = [(row, np.ones_like(lit)), (row["by_light"]["lit"], lit), (row["by_light"]["unlit"], ~lit)]
    for group in prior.GROUPS:
        selections.append((row["groups"][group], data["group"] == group.encode()))
    for saved, take in selections:
        expected = scores.summarize(values, take)
        n = int(take.sum())
        correct = good["board"][i, take]
        expected.update(change_mae=int(step[take].sum())/(n*16384),
                        board_change_mae=int(region[take].sum())/(n*9216),
                        drift_mae=int(full[take].sum())/(n*16384),
                        board_drift_mae=int(board[take].sum())/(n*9216),
                        edge_drift_mae=int(errors[take].sum())/int(edges[take].sum()),
                        fixed_correct=int(((step[take] == 0) & correct).sum()),
                        two_cycle_correct=int((t["two_cycle"][i, take] & correct).sum()),
                        same_first=int((full[take] == 0).sum()), board_same_first=int((board[take] == 0).sum()),
                        fixed=int((step[take] == 0).sum()), board_fixed=int((region[take] == 0).sum()),
                        two_cycle=int(t["two_cycle"][i, take].sum()))
        compare(saved, expected, f"pass {tick}")
        for name, mask in good.items():
            compare(saved["history"][name], history(mask[:tick, take]), f"pass {tick}, {name}")


def decision(good, lit):
    board = good["board"]
    cmd = good["command"]
    def kept(a):
        initially = a[0]
        return bool(initially.any() and a[-1, initially].sum()*100 >= initially.sum()*99)
    checks = dict(boards=kept(board), commands=kept(cmd[:, lit]),
                  unlit=bool((~cmd[-1, ~lit]).sum()*100 <= (~lit).sum()))
    return dict(stable=all(checks.values()), **checks)


def arm(out, sigma, data, model, archived, summary):
    rows = summary["arms"][str(sigma)]
    prior.check_scores(data[sigma], data, summary["inputs"][str(sigma)])
    with np.load(out/f"trace_{sigma}.npz", allow_pickle=False) as f:
        t = dict(f)
    require(t["exact_frames"].shape == (1000, 1224), "Unexpected trace length")
    lit = data["actions"] != b"?"
    check_trace(t, data["target"], data[sigma], lit)
    good = cohorts(t, lit)
    compare(summary["decision"][str(sigma)], decision(good, lit), "stability")
    prev, older, first = data[sigma], None, None
    last, count, worst, mean = 0, 0, 0, 0
    for tick in SAVES:
        frames = read(out/f"frames/{sigma}_{tick}.npz")
        if tick == 1:
            exact(frames, read(archived), "archived first pass")
            first = frames
        check_saved(t, data, frames, first, rows, tick, good)
        if tick == last+1:
            transition(frames, prev, older, t["change"][tick-1], t["board_change"][tick-1],
                       t["two_cycle"][tick-1])
            n, pixel, avg = prior.replay(model, prev, frames)
            count, worst, mean = count+n, max(worst, pixel), max(mean, avg)
        else:
            # An exact fixed point cannot later change. A two-cycle repeats after an even gap.
            repeated = (t["change"][last-1] == 0) | (t["two_cycle"][last-1] & ((tick-last) % 2 == 0))
            require(np.array_equal(prev[repeated], frames[repeated]), "Saved images broke a repeat")
            if tick == last+2:
                cycle = (prev == frames).all((1, 2, 3)) & (t["change"][tick-1] > 0)
                exact(t["two_cycle"][tick-1], cycle, "two-cycle across gap")
        older, prev, last = prev if tick == last+1 else None, frames, tick
    print("Sigma", sigma, "matched archived first pass, saved scores, transition and history checks.",
          "Sampled CPU clips", count, "worst pixel and batch MAE", worst, mean, flush=True)


def verify(out, parent):
    files = manifest(parent, PARENT)
    verified(parent, files, "samples.npz")
    verified(parent, files, "Denoise/vision_20000.pt")
    data = prior.samples(parent)
    model = printed_train.vision("cpu").eval().requires_grad_(False)
    prior.weights(parent/"Denoise", "Denoise", 20000, model)
    summary = json.loads((out/"summary.json").read_text())
    require(summary["number"] == 438 and summary["threshold"] == 114.375, "Wrong summary metadata")
    expected = {f"{s}_{k}.npz" for s in SIGMAS for k in SAVES}
    require({p.name for p in (out/"frames").glob("*.npz")} == expected, "Different saved passes")
    for sigma in SIGMAS:
        path = verified(parent, files, f"recon/Denoise_20000_{sigma}.npz")
        arm(out, sigma, data, model, path, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "parent"):
        parser.add_argument("--"+name, type=Path, required=True)
    verify(**vars(parser.parse_args()))
