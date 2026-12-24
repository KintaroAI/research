"""Task 00433. Show the six resumed predictors and each one's own 100k baseline."""
import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from command_media import compact, page
import cursor_media as cm
from cursor_media import INK, MINT, NOTE, PINE, RUST, PEACH
import cursormillion_scores as checks
from cursormillion_scores import TICKS
from cursorwidth_media import ARMS, COLORS, percent, records, smallest
import cursorwidth_scores as widths_checks
from deepgrowth_media import packed, pairs
from priming_audit import require
from ratecontrol_check import manifest, verified
import square_media as sm
import square_world as world


START, MILLION, FINAL = 100000, 1000000, 1100000


def collect(out, parent, widths):
    d = json.loads((out/"summary.json").read_text())
    require(d["number"] == 418 and tuple(d["ticks"]) == TICKS and set(d["arms"]) == set(ARMS),
            "Incomplete cursor continuation")
    starts = widths_checks.inputs(parent)[0]
    files = manifest(widths, checks.WIDTHS_ARCHIVE)
    runs = {a: {} for a in ARMS}
    for a in ARMS:
        entry = d["arms"][a]
        commands = {}
        for t in TICKS:
            filename = f"{a}/forecasts/{t}.npz"
            with np.load(out/filename, allow_pickle=False) as f:
                data = dict(f)
            if t == START:
                with np.load(verified(widths, files, filename), allow_pickle=False) as old:
                    checks.identical(dict(old), data)
            rows = records(data, entry["scores"][str(t)], starts)
            runs[a][t] = rows
            commands[str(t)] = {k: sum(r["a"][0] == k for r in rows[:180]) for k in "UDLRC?"}
            groups = pairs(runs[a][START][:180], rows[:180])
            require({k: len(v) for k, v in groups.items()} == d["paired"][a][str(t)],
                    f"Wrong comparison with {a} at 100k for {t}")
        require(checks.summarize(int(a[1:]), TICKS, entry["scores"], commands) == entry,
                f"Wrong summary for {a}")
    return d, runs


def short(t):
    return {None: "—", MILLION: "1M", FINAL: "1.1M"}.get(t) or compact(t)


def first_drop(d, a):
    first = d["arms"][a]["first80"]
    if first is not None:
        return next((t for t in TICKS if t > first and percent(d, a, t) < 80), None)
    return None


def smallest_at(d, t):
    return next((a for a in reversed(ARMS) if percent(d, a, t) >= 80), None)


def illustration(d):
    """Narrowest width meeting the final threshold. Use W192 if none qualify."""
    return smallest(d, "strong") or ARMS[0]


def shots(d, runs):
    """Always use start 1. Add one gain and one loss, if present, at the final check."""
    cases = {(t, 0): None for t in TICKS}
    a = illustration(d)
    groups = pairs(runs[a][START][:180], runs[a][FINAL][:180])
    for key in ("gained", "lost"):
        if groups[key]:
            cases[FINAL, groups[key][0]] = key
    return [(t, q, change) for (t, q), change in sorted(cases.items())]


def dashboard(out, d, runs):
    atlas = world.boards().transpose(1, 2, 0, 3).reshape(36*64, 36*64)
    cases = {a: {t: [packed(r) for r in rows] for t, rows in times.items()} for a, times in runs.items()}
    obj = dict(d, order=ARMS, colors=COLORS, runs=cases, atlas=cm.png(atlas), groups=cm.GROUPS,
               shots=shots(d, runs), example=illustration(d), drop={a: first_drop(d, a) for a in ARMS})
    template = Path(__file__).with_suffix(".html").read_text()
    require(template.count("__DATA__") == 1, "Missing comparison data")
    payload = json.dumps(obj, allow_nan=False, separators=(",", ":"))
    (out/"comparison.html").write_text(template.replace("__DATA__", payload))


def overview(d):
    p = page(d, "A million more cursor demonstrations", "100k restored   /   1.1M total   /   Six widths")
    p.text(40, 137, "First target clicked within 12 actions on 180 held starts. Times are cumulative. The first column resumes the earlier run.", 18, NOTE)
    p.text(43, 188, "Width", 17, NOTE, True)
    for i, t in enumerate(TICKS):
        p.text(155+87*i, 188, short(t), 17, NOTE, True, "mm")
    for j, a in enumerate(ARMS):
        y = 236+51*j
        p.text(43, y, a, 19, COLORS[a], True)
        for i, t in enumerate(TICKS):
            x = 155+i*87
            v = percent(d, a, t)
            color, text = (PINE, "white") if v >= 80 else ((PEACH, RUST) if v < 10 else (MINT, INK))
            p.box(x-41, y-22, 82, 44, color, 7)
            p.text(x, y, f"{v:.1f}%", 17, text, True, "mm")
    p.text(40, 550, "Dark green marks at least 80%. Peach marks below 10%. The boxes below show the smallest tested width at 80% or more.", 18, NOTE)
    certificates = [("At 100k", smallest_at(d, START)), ("At 1M", smallest_at(d, MILLION)),
                    ("At 1.1M", smallest_at(d, FINAL)), ("At 1M and 1.1M", smallest(d, "sustained"))]
    for i, (title, winner) in enumerate(certificates):
        x = 38+305*i
        p.box(x, 578, 292, 61, "white", 8)
        p.text(x+15, 608, title, 17, NOTE, True)
        p.text(x+277, 608, winner or "None", 20, PINE, True, "rm")
    p.text(40, 682, "Each model kept its own weights and Adam state. One sequence per width, six blocks, four heads and frozen vision.", 18, NOTE)
    return p


def components(d):
    p = page(d, "What changed from 100k to 1.1M?", "Paired starts   /   Each width against its own 100k result")
    p.text(40, 136, "Gains count first clicks newly achieved. Losses count first clicks lost. Gap is the change in percentage points.", 18, NOTE)
    xs = (45, 194, 324, 432, 520, 628, 755, 873, 997, 1154)
    headings = ("Model", "First ≥80%", "Drop", "Gains", "Losses", "Gap", "First", "Both", "Off target", "Aligned")
    for i, (x, text) in enumerate(zip(xs, headings, strict=True)):
        p.text(x, 189, text, 17, NOTE, True, "mm" if i else "lm")
    for j, a in enumerate(ARMS):
        y = 235+47*j
        p.box(36, y-21, 1209, 42, "white" if j % 2 == 0 else cm.PALE, 7)
        p.text(xs[0], y, a, 19, COLORS[a], True)
        c = d["paired"][a][str(FINAL)]
        first = percent(d, a, FINAL)
        immediate = d["arms"][a]["opening"][str(FINAL)]["C"]
        values = (short(d["arms"][a]["first80"]), short(first_drop(d, a)), str(c["gained"]), str(c["lost"]),
                  f"{first-percent(d,a,START):+.1f}", f"{first:.1f}%", f'{percent(d,a,FINAL,"second"):.1f}%',
                  f"{100*immediate/180:.1f}%", f'{percent(d,a,FINAL,group="click"):.1f}%')
        for i, v in enumerate(values, 1):
            p.text(xs[i], y, v, 18, PINE if i == 6 else INK, True, "mm")
    p.text(40, 521, "Drop marks the first check below 80% after reaching it. A dash means the event was never observed.", 18, NOTE)
    p.text(40, 555, "First and Both measure completed targets at 1.1M. The final two columns count immediate clicks at 1.1M as a percentage", 18, NOTE)
    p.text(40, 584, "of 180 held starts away from the target and 36 separate starts already on the target.", 18, NOTE)
    failed = ", ".join(a for a in ARMS if d["arms"][a]["failed"]) or "None"
    p.text(40, 636, "Below 10% held first clicks at 900k, 1M and 1.1M", 18, INK, True)
    p.text(1238, 636, failed, 18, RUST, True, "rm")
    p.text(40, 686, "Only the tested widths and learning rate are covered. Performance between checks was not measured.", 18, NOTE)
    return p


def scene(d, rows, t, q, step, length, change):
    title = f"{t:,} total demonstrations"
    p = page(d, title, f"Held-out start {q+1}    /    Decision {step+1} of {length} shown")
    if change:
        verb = "now clicks the first ring after missing at 100k" if change == "gained" else "now misses after clicking the first ring at 100k"
        note = f"Illustrative example. First held start where {illustration(d)} {verb}."
    else:
        note = "Fixed example at start 1. Move the cross to the ring and click within 12 decisions."
    p.text(40, 136, note, 19, NOTE)
    for j, a in enumerate(ARMS):
        row = rows[a]
        x = 140+j*200
        end = row["hit"][0] or 12
        i = min(step, end-1)
        p.box(x-95, 164, 190, 435, "white", 13)
        p.text(x, 200, a, 25, COLORS[a], True, "mm")
        p.text(x, 231, f'{d["arms"][a]["parameters"]:,} params', 16, NOTE, False, "mm")
        p.text(x, 265, f"{percent(d,a,t):.1f}% first clicks", 17, INK, True, "mm")
        p.tile(x-84, 291, 168, world.draw(*row["b"][i]))
        cmd = row["a"][i]
        if step >= end:
            p.text(x, 490, "Finished", 21, PINE, True, "mm")
            p.text(x, 521, f"Click at step {end}", 16, PINE, True, "mm")
        else:
            status, color = cm.event(row, i) if cmd != "?" else ("Tie, no move", RUST)
            p.text(x, 490, sm.CUES.get(cmd, "Tie"), 21, COLORS[a], True, "mm")
            p.text(x, 521, status, 16, color, True, "mm")
        for k, code in enumerate(row["a"][:i+1]):
            xx = x-77+14*k
            if k == i:
                p.box(xx-7, 548, 14, 27, MINT if k+1 == row["hit"][0] else cm.PALE, 4)
            p.text(xx, 561, code, 14, INK, True, "mm")
    p.text(40, 642, "Boards show the moment before each command. A successful trial holds the click position. Rates cover all 180 starts.", 18, NOTE)
    p.text(40, 682, "U, D, L, R and C mean up, down, left, right and click. The brightest command square across forecast frames +1 to +4 wins.", 18, NOTE)
    return p


def sequence(d, runs, pages):
    """Each decision is held for eight video frames after a longer first look."""
    yield pages[0], 14*cm.FPS
    for t, q, change in shots(d, runs):
        rows = {a: runs[a][t][q] for a in ARMS}
        length = max(r["hit"][0] or 12 for r in rows.values())
        for i in range(length):
            yield scene(d, rows, t, q, i, length, change), 2*cm.FPS if i == 0 else 8
    yield pages[1], 14*cm.FPS


def render(out, parent, widths):
    d, runs = collect(out, parent, widths)
    pages = overview(d), components(d)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    cm.chart(pages, out/"images/accuracy.png")
    dashboard(out, d, runs)
    writer = imageio_ffmpeg.write_frames(str(out/"videos/forecast.mp4"), cm.SIZE, fps=cm.FPS,
                                        codec="libx264", quality=None, macro_block_size=8,
                                        output_params=["-crf", "14", "-preset", "veryfast", "-threads", "2",
                                                       "-movflags", "+faststart"])
    writer.send(None)
    try:
        for p, count in sequence(d, runs, pages):
            image = p.image.tobytes()
            for _ in range(count):
                writer.send(image)
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--widths", type=Path, required=True)
    render(**vars(parser.parse_args()))
