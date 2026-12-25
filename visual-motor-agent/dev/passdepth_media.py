"""Task 00458. Compare training changes with identical raw feedback at evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from boardvision_media import COMMANDS, NOTE, TEXT, atlas, center, save_chart, sheet
from boardvision_scores import THRESHOLD
from cmdtexture import ARMS, SIGMAS
from cmdtexture_media import COUNTS, TINTS, details, report
from cursor_media import FPS, png
from cursortemp_media import video
from flatstrip_media import read, selection
from manyblocks_media import HALF, PAIRS, slot
from priming_audit import require
from ratecontrol_check import manifest, verified
from twopass_media import PASSES, commands
from visionloop_objects import classify

MODELS = ("Twice", "Noisy", "Ten")
LAST = PASSES[-1]


def keys(arm, sigma, k):
    return tuple(f"{model if k else 'input'}_{arm}_{sigma}_{k}" for model in MODELS)


def diagnostics(results):
    """Choose two *illustrations*, never used for the aggregate scores.

    First prefer a Twice error avoided by both alternatives. Then prefer a
    remaining error that distinguishes Noisy and Ten. Prefer intact first
    passes, then Speckled, lower initial noise and the first matching index.
    """
    picked = []
    for want_gain in (True, False):
        choices = []
        for light_id, light in enumerate(("Speckled", "Uniform", "Off")):
            for s in SIGMAS:
                start, end = results[light, s]
                before, noisy, ten = end
                mask = (~before & (noisy | ten)) if want_gain else (~noisy | ~ten)
                prefer = (noisy & ten) if want_gain else (noisy != ten)
                for i in np.flatnonzero(mask):
                    if (light, s, i) in picked:
                        continue
                    rank = (not start[:, i].all(), not prefer[i], light_id, s, int(i))
                    choices.append((rank, (light, s, int(i))))
        picked.append(min(choices)[1] if choices else None)
    # With no qualifying failure, keep a known layout from vm-00442.
    for fixed in (("Speckled", 0, 36), ("Uniform", 0, 13), ("Off", 0, 36)):
        if None in picked and fixed not in picked:
            picked[picked.index(None)] = fixed
    return picked


def gallery(starts, counts, actions, picked):
    """Keep the six old layouts and add the chosen cases across all counts."""
    previous = selection(starts, counts, actions)
    bases = [r["base"] for r in previous if r["count"] == 0]
    for _, _, i in picked:
        if i % PAIRS not in bases:
            bases.append(i % PAIRS)
    rows = []
    for count in COUNTS:
        for b in bases:
            i = b+count*PAIRS
            rows.append(dict(index=i, base=b, count=count, start=starts[i, :count+2].tolist(),
                             action=actions[i].decode()))
    return rows


def example(rows, stats, i, arm, sigma, frame=0, *, prefer_new=False):
    """Focus the actual wrong tile, or the cursor if the selected board is intact."""
    row = rows[i]
    c, g, *blocks = row["start"]
    cell = c
    mistakes = []
    names = keys(arm, sigma, LAST)
    for j in ((1, 2, 0) if prefer_new else (0, 1, 2)):
        first = stats[names[j]]["first"][i]
        if max(first) >= 0:
            if not mistakes:
                frame = next(t for t, tile in enumerate(first) if tile >= 0)
                cell = first[frame]
            mistakes.append(MODELS[j])
    focus = ("Overlap" if c == cell == g else "Cursor" if cell == c else
             "Target" if cell == g else "Obstacle" if cell in blocks else "Empty")
    return dict(i=i, light=arm, sigma=sigma, t=frame, cell=cell, focus=focus, mistakes=mistakes)


def collect(out, baseline):
    from passdepth import BASELINE

    files = manifest(baseline, BASELINE)
    source = verified(baseline, files, "samples.npz")
    roots = (baseline, out/"Noisy", out/"Ten")
    for directory in roots[1:]:
        with (directory/"samples.npz").open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == files["samples.npz"],
                    "The models must see identical inputs")

    def path(j, name):
        return roots[j]/name if j else verified(baseline, files, name)

    outcomes, history = {}, {}
    for arm in ARMS:
        for s in SIGMAS:
            ends = []
            for j, name in enumerate(keys(arm, s, LAST)):
                with np.load(path(j, f"trace_{arm}_{s}.npz"), allow_pickle=False) as f:
                    board = f["exact_frames"] == 4
                    command = (~f["false_positive"] if arm == "Off" else
                               f["command_correct"] & ~f["lit_below_threshold"])
                require(board.shape == command.shape == (LAST, HALF), "Bad feedback history")
                ends.append(board[[0, -1]])
                history[name] = dict(board=board.all(0), command=command.all(0),
                                     final=board[-1], first=np.where(board.all(0), 0, (~board).argmax(0)+1))
            outcomes[arm, s] = np.stack(ends, axis=1)
    picked = diagnostics(outcomes)
    data, stats, totals = {}, {}, {}
    with np.load(source, allow_pickle=False) as samples:
        rows = gallery(samples["starts"], samples["counts"], samples["actions"], picked)
        ids = np.array([r["index"] for r in rows])
        truth = classify(samples["Off_0"])
        for name, metrics in history.items():
            totals[name] = {k: int(v.sum()) for k, v in metrics.items() if k != "first"}
            totals[name]["first"] = metrics["first"][ids].tolist()
        for arm in ARMS:
            for s in SIGMAS:
                for k in PASSES:
                    for j, name in enumerate(keys(arm, s, k)):
                        if name in data:
                            continue
                        frames = read(path(j, f"frames/{arm}_{s}_{k}.npz")) if k else samples[f"{arm}_{s}"]
                        data[name] = frames[ids]
                        stats[name] = report(frames, truth, ids)
                        stats[name]["command"] = commands(data[name])
                        if k == LAST:
                            np.testing.assert_array_equal((np.array(stats[name]["wrong"]) == 0).all(1),
                                                          history[name]["final"][ids])
                            require(sum(stats[name]["exact"]) == totals[name]["final"], "Inconsistent score")
    cases = [example(rows, stats, int(np.flatnonzero(ids == i)[0]), a, s, prefer_new=(j == 1))
             for j, (a, s, i) in enumerate(picked)]
    return rows, data, stats, totals, cases


def dashboard(rows, data, stats, totals, cases):
    content = dict(rows=rows, arms=MODELS, colors=TINTS, lights=ARMS, commands=COMMANDS,
                   sigmas=SIGMAS, counts=COUNTS, passes=PASSES, reports=stats, threshold=THRESHOLD,
                   keys={f"{a}_{s}_{k}": keys(a, s, k) for a in ARMS for s in SIGMAS for k in PASSES},
                   totals=totals, examples=cases, tiles={name: png(atlas(frames)) for name, frames in data.items()})
    # The native board controls and all pixel-level inspection tools are shared with vm-00442.
    root = Path(__file__)
    page = root.with_suffix(".html").read_text()
    board = root.with_name("boardvision_media.html").read_text()
    texture = root.with_name("cmdtexture_media.html").read_text()
    flat = root.with_name("flatstrip_media.html").read_text()
    for tag, source, start, end in (
            ("STYLE", texture, "__STYLE__", "</style>"),
            ("BASE", board, "<style>", "</style>"),
            ("FIELDS", flat, '<div class="controls">', '<section class="box">'),
            ("READER", board, "const pressed=", "function region("),
            ("CARDS", texture, "const active=", "function strip("),
            ("CONTROLS", texture, "function chooseLayout()", '$("reset").onclick=')):
        pos = source.index(start)
        section = source[pos:source.index(end, pos)].replace("__STYLE__", "__BASE__")
        require(page.count("__"+tag+"__") == 1, "Missing viewer section")
        page = page.replace("__"+tag+"__", section)
    require(page.count("__PAYLOAD__") == 1, "Missing gallery data")
    return page.replace("__PAYLOAD__", json.dumps(content, separators=(",", ":")))


def panels(rows, data, case, k):
    i, t = case["i"], case["t"]
    u, v = center(case["cell"])
    for name in keys(case["light"], case["sigma"], k):
        board = data[name][i, t]
        command, _ = details(board, rows[i])
        yield name, board, command, board[v-4:v+4, u-4:u+4]


def still(rows, data, cases):
    p = sheet((960, 936))
    p.text(30, 32, "VM 00443    /    BOARD VISION", 15, TINTS[-1], True)
    p.text(930, 32, "Matched inputs    /    Raw feedback", 15, NOTE, True, "rm")
    p.text(30, 76, "Which details survive 1,000 passes?", 31, TEXT, True)
    p.text(30, 116, "Twice learned from two passes. Noisy added noise on the second. Ten learned from ten in sequence.", 16, NOTE)
    for j, label in enumerate(MODELS):
        p.text(277+262*j, 164, label, 19, TINTS[j], True, "mm")
    for n, k in enumerate((1, LAST, 1, LAST)):
        case = cases[n//2]
        row = rows[case["i"]]
        y = 204+176*n
        p.box(30, y-18, 900, 1, "#38424f")
        for dy, text in enumerate((f'Layout {row["base"]+1} · F{case["t"]+1}',
                                   f'{case["light"]} · σ {case["sigma"]}',
                                   f'{row["count"]} block'+("s" if row["count"] != 1 else ""),
                                   f"Pass {k:,}")):
            p.text(30, y+18+dy*31, text, 14, TEXT if dy == 3 else NOTE, True)
        for j, (_, frame, command, crop) in enumerate(panels(rows, data, case, k)):
            x = 172+262*j
            p.tile(x, y+4, 128, frame)
            p.tile(x+143, y, 64, command)
            p.tile(x+143, y+72, 64, crop)
    p.text(30, 902, "Insets show the command above the selected board cell. F marks the frame. Examples chosen after scoring.", 15, NOTE)
    return p


def moments(rows, stats, cases):
    for case in cases:
        for k in PASSES:
            yield case, k, 4 if k in (0, LAST) else 2
    for pos, count, light, sigma, t in ((0, 0, "Speckled", 0, 0), (1, 0, "Uniform", 0, 0),
                                        (0, 10, "Speckled", 25, 1), (5, 4, "Off", 25, 2)):
        case = example(rows, stats, slot(rows, pos, count, False), light, sigma, t)
        for k in (0, 1, LAST):
            yield case, k, 3


def scene(rows, data, stats, case, k):
    p = sheet((1280, 720))
    row = rows[case["i"]]
    count = row["count"]
    label = COMMANDS[row["action"]]
    p.text(36, 34, "VM 00443    /    BOARD VISION", 18, TINTS[-1], True)
    p.text(1244, 34, f'Layout {row["base"]+1}   /   Frame {case["t"]+1} of 4', 18, NOTE, True, "rm")
    title = f'{case["light"]}    ·    {count} obstacle{"s" if count != 1 else ""}    ·    σ {case["sigma"]}'
    p.text(36, 82, title, 28, TEXT, True)
    p.text(1244, 82, f"Pass {k:,}" if k else "Input", 26, TINTS[1], True, "rm")
    for j, (name, frame, command, crop) in enumerate(panels(rows, data, case, k)):
        mid = 228+412*j
        p.text(mid, 135, MODELS[j], 23, TINTS[j], True, "mm")
        p.tile(mid-128, 157, 256, frame)
        for offset, tile, title in ((-72, command, label+" square"), (72, crop, case["focus"]+" cell")):
            p.text(mid+offset, 436, title, 16, NOTE, False, "mm")
            p.tile(mid+offset-64, 456, 128, tile)
        p.text(mid, 616, f'{stats[name]["exact"][count]} / 72 boards intact', 20, TINTS[j], True, "mm")
    p.text(640, 658, "Twice trained on two passes. Noisy added noise on the second. Ten trained on ten consecutive passes.", 18, TEXT, False, "mm")
    p.text(640, 692, "Only the initial input can contain noise here. Scores require all objects correct in all four frames across 72 layouts.", 16, NOTE, False, "mm")
    return p


def render(out, baseline):
    rows, data, stats, totals, cases = collect(out, baseline)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    (out/"comparison.html").write_text(dashboard(rows, data, stats, totals, cases))
    save_chart(still(rows, data, cases).image, out/"images/accuracy.png")
    video(out, ((scene(rows, data, stats, c, k), seconds*FPS)
                for c, k, seconds in moments(rows, stats, cases)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    render(**vars(parser.parse_args()))
