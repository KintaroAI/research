"""Task 00436. Show decaying familiarity during play and the original frozen game."""
import argparse
import base64
import json
from pathlib import Path
import zlib

import imageio_ffmpeg
import numpy as np

from command_media import page
import cursor_media as cm
from cursor_media import INK, MINT, NOTE, PINE, RUST, BLUE, PEACH, PALE
from cursor_world import COMMANDS, move
from cursorfade_scores import ARMS, SOURCE, LOOPS, START, END, TICKS
from cursorloop_media import Episode, event, measured, percent, resume, status
from deepgrowth_media import packed
from deepgrowth_scores import identical
from priming_audit import require
from ratecontrol_check import manifest, verified
from selfplay_media import records
import square_world as world


FAILED_END = 56000
MAIN = ("Slow", "Fade")
FIXED = ("Stuck", "Rescue")
ALPHA = dict(Slow=0., Fade=.18, Stuck=0., Rescue=.18)
CODES = np.array(list(COMMANDS), "S1")
COLORS = (BLUE, PINE)


def winners(levels):
    tie = (levels == levels.max(-1, keepdims=True)).sum(-1) > 1
    return np.where(tie, b"?", CODES[levels.argmax(-1)])


def brightness(cells):
    """Average all 256 predictions in the native 0–1 range before display rounding."""
    return cells.mean(axis=(-4, -2, -1), dtype=np.float64)


def verify_commands(levels, familiarity, actions, proposals, alpha):
    require(levels.shape == familiarity.shape and familiarity.dtype == np.float64
            and (familiarity >= 0).all(), "Invalid visit counts")
    np.testing.assert_array_equal(winners(levels), proposals, strict=True)
    np.testing.assert_array_equal(winners(levels-alpha*familiarity), actions, strict=True)


def live_rows(data, arm, episode):
    """Preserve unrounded means, visit sums and outcome errors for every decision."""
    means, visits = brightness(data["squares"]), data["familiarity"]
    actual, proposed = data["actions"], data["proposed"]
    verify_commands(means, visits, actual, proposed, ALPHA[arm])
    rows = []
    for i, (pred, act) in enumerate(zip(proposed, actual, strict=True)):
        if data["reset"][i]:
            episode = Episode(episode.number+1)
        p, a = pred.decode(), act.decode()
        b, z = data["before"][i].tolist(), data["after"][i].tolist()
        hit = a == "C" and b[0] == b[1]
        require(z[0] == move(b[0], a) and (z[1] != b[1]) == hit, "Incorrect live outcome")
        repeated = z == b or tuple(z) in episode.tried
        require(bool(data["repeated"][i]) == repeated, "Wrong repeat indicator")
        require(bool(data["update"][i]) == (arm in MAIN), "Wrong training condition")
        rows.append(dict(b=b, z=z, p=p, a=a, means=means[i].tolist(), visits=visits[i].tolist(),
                         episode=int(episode.number), origin=list(episode.origin or b),
                         step=episode.step+1, leg=episode.leg, turn=episode.turn+1,
                         repeated=repeated, error=float(data["errors"][i, 2])))
        episode.remember(tuple(b), a)
    return rows


def collect(out, parent, loops):
    d = json.loads((out/"summary.json").read_text())
    require(d["number"] == 421 and set(d["arms"]) == set(ARMS) == set(ALPHA), "Wrong comparison")
    files = manifest(parent, SOURCE)
    with np.load(verified(parent, files, "Lit/Live/stream.npz"), allow_pickle=False) as f:
        prefix = {k: f[k][:START] for k in ("before", "actions", "reset")}
    files = manifest(loops, LOOPS)
    earlier = json.loads(verified(loops, files, "summary.json").read_text())
    for span in ("last", "all"):
        require(d["escape"]["live"][span] == earlier["arms"]["Escape"]["live"][span],
                "Wrong archived Escape comparison")
    live, frozen, starts = {}, {}, None
    for arm in ARMS:
        folder = out/"arms"/arm
        meta = d["arms"][arm]
        with np.load(folder/"stream.npz", allow_pickle=False) as f:
            rows = live_rows(dict(f), arm, resume(prefix))
        n = (END if arm in MAIN else FAILED_END)-START
        require(len(rows) == n == meta["live"]["all"]["moves"], "Incorrect live stream length")
        require(sum(r["p"] != r["a"] for r in rows) == meta["live"]["all"]["overrides"],
                "Wrong override count")
        live[arm] = rows
        frozen[arm] = {}
        for t in TICKS if arm in MAIN else (FAILED_END,):
            path = f"arms/{arm}/forecasts/{t}.npz"
            with np.load(out/path, allow_pickle=False) as f:
                data = dict(f)
            if arm in ("Slow", "Stuck") and t == FAILED_END:
                with np.load(verified(loops, files, path), allow_pickle=False) as old:
                    identical(dict(old), data)
            if starts is None:
                starts = data["starts"]
            frozen[arm][t] = records(data, "Standard", meta["scores"][str(t)], starts)
    return d, live, frozen


def stories(d):
    """Center the windows on actual events. Keep a fixed late example even without changes."""
    clips = []
    for a, b in (MAIN, FIXED):
        meta = d["arms"][b]["live"]
        end = END if b == "Fade" else FAILED_END
        focus = meta["first_discounted"] or meta["first_familiar"]
        if focus is None:
            focus = START+1
        lo = max(START+1, min(end-13, focus-3))
        clips.append((a, b, lo, lo+13))
        override = meta["first_override"]
        if override and not lo <= override <= lo+13:
            lo = max(START+1, min(end-13, override-3))
            clips.append((a, b, lo, lo+13))
        if b == "Fade" and clips[-1][3] < end-11:
            clips.append((a, b, end-11, end))
    return clips


def dashboard(out, d, live, frozen, lights):
    atlas = world.boards().transpose(1, 2, 0, 3).reshape(36*64, 36*64)
    masks = lights[:, 0].reshape(400, 250, 8, 8).transpose(0, 2, 1, 3).reshape(3200, 2000)
    games = {a: {t: [packed(r) for r in rows] for t, rows in tests.items()} for a, tests in frozen.items()}
    # Preserve all trajectories, including the full precision of a very narrow win.
    source = json.dumps(dict(live=live, frozen=games), allow_nan=False, separators=(",", ":")).encode()
    archive = base64.b64encode(zlib.compress(source, level=5)).decode("ascii")
    payload = dict(d, order=ARMS, alpha=ALPHA, groups=cm.GROUPS, ticks=TICKS,
                   atlas=cm.png(atlas), masks=cm.png(masks), stories=stories(d), archive=archive)
    html = Path(__file__).with_suffix(".html").read_text()
    require(html.count("__DATA__") == 1, "Missing viewer data field")
    text = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    (out/"comparison.html").write_text(html.replace("__DATA__", text))


def summary_page(d):
    p = page(d, "Can fading familiarity break a loop?", "Slow learning   /   Separate test with fixed weights")
    p.text(40, 132, "Each visit to a command’s remembered destination halves in weight every four turns. Fade and Rescue subtract", 18, NOTE)
    p.text(40, 161, "0.18 times the sum of these weights from the command’s predicted brightness. Memory clears each episode.", 18, NOTE)
    xs = (50, 215, 343, 473, 611, 752, 909, 1060, 1187)
    for j, label in enumerate(("Method", "New", "Moved", "Still", "Reduced", "Changed", "Hits", "Live rate", "Test")):
        p.text(xs[j], 204, label, 17, NOTE, True, "mm" if j else "lm")
    for title, keys, y in (("Training   /   Final 10,000 decisions, ending at 150,000", MAIN, 246),
                           ("Failed weights held fixed   /   Final 1,000 decisions, ending at 56,000", (*FIXED, "Escape"), 382)):
        p.text(43, y, title, 18, INK, True)
        for i, arm in enumerate(keys):
            meta = d["escape"] if arm == "Escape" else d["arms"][arm]
            row = meta["live"]["last"]
            score = meta["scores"][str(END if arm in MAIN else FAILED_END)]["held"]
            n = row["moves"]
            vals = (arm, percent(row["novel"], n), percent(row["cursor_moved"], n),
                    percent(row["stalled"], n), f'{row["discounted"]:,}' if arm != "Escape" else "—",
                    f'{row["overrides"]:,}', f'{row["hits"]:,}/{row["goals"]:,}', percent(row["hits"], row["goals"]),
                    percent(score["hit"], 180))
            yy = y+39+i*39
            p.box(38, yy-18, 1205, 36, "white" if i != 1 else MINT, 6)
            for j, value in enumerate(vals):
                p.text(xs[j], yy, value, 17, PINE if i == 1 else INK, j in (0, 1, 7, 8), "mm" if j else "lm")
    lines = [
        "New counts outcome boards unseen in this episode. Moved tracks the cursor alone. Still counts unchanged boards.",
        "Reduced counts penalties on the brightest proposal. Changed counts different actions. Escape blocks repeats outright.",
        "Hits count successful clicks per resolved attempt. Test measures first clicks on 180 held starts with penalties off.",
        "Only the training pair updates weights. Stuck, Rescue and the earlier Escape all share the same failed predictor.",
    ]
    for i, s in enumerate(lines):
        p.text(40, 560+40*i, s, 17, INK if i == 3 else NOTE, i == 3)
    return p


def stages(d):
    p = page(d, "Did the action rule change learning?", "100,000 extra decisions   /   One sequence per method")
    p.text(40, 131, "Live play in ten consecutive blocks of 10,000", 20, INK, True)
    p.text(679, 131, "Frozen first clicks and both targets", 20, INK, True)
    for j, x in enumerate((40, 679)):
        names = ("End", "Slow", "Fade", "Reduced", "Changed") if j == 0 else ("Total", "Slow 1", "Fade 1", "Slow 2", "Fade 2")
        for k, name in enumerate(names):
            p.text(x+61+116*k, 184, name, 17, NOTE, True, "mm")
    for i, (left, right) in enumerate(zip(*(d["arms"][a]["live"]["intervals"] for a in MAIN), strict=True)):
        vals = (f'{right["end"]//1000}k', percent(left["novel"], left["moves"]),
                percent(right["novel"], right["moves"]), f'{right["discounted"]:,}', f'{right["overrides"]:,}')
        y = 229+i*35
        p.box(40, y-16, 580, 32, "white" if i % 2 == 0 else PALE, 5)
        for k, value in enumerate(vals):
            p.text(101+k*116, y, value, 17, PINE if k == 2 else INK, k in (2, 4), "mm")
    for i, t in enumerate(TICKS):
        y = 229+i*35
        p.box(679, y-16, 580, 32, MINT if t >= 125000 else ("white" if i % 2 == 0 else PALE), 5)
        values = [f"{t//1000}k"]+[percent(d["arms"][a]["scores"][str(t)]["held"][k], 180)
                                  for k in ("hit", "second") for a in MAIN]
        for j, value in enumerate(values):
            p.text(740+j*116, y, value, 17, PINE if j in (2, 4) else INK, j in (2, 4), "mm")
    p.text(677, 524, "Green rows test retention. Each must reach at least 80%", 17, NOTE)
    p.text(677, 553, "on the first target. The action rule is off during tests.", 17, NOTE)
    slow, fade = (d["arms"][a]["live"]["all"]["overrides"] for a in MAIN)
    p.text(40, 603, f"Changed moves across 100,000 decisions    /    Slow {slow:,}     Fade {fade:,}", 20, INK, True)
    p.text(40, 648, "Left    /    Rates count new boards per decision within episodes. Counts show reduced proposals and overrides in Fade.", 17, NOTE)
    p.text(40, 682, "Right    /    1 means the first target clicked, 2 means both clicked in order. The time between checks varies.", 17, NOTE)
    return p


def scene(d, live, lights, story, t):
    left, right, _, _ = story
    i = t-START-1
    rows = [live[a][i] for a in (left, right)]
    p = page(d, f"Live decision {t:,}", status(rows))
    training = left in MAIN
    title = "Learning after every decision" if training else "Failed predictor with fixed weights"
    p.text(40, 130, title, 21, INK, True)
    p.text(1236, 130, "Columns show up, down, left, right and click.", 18, NOTE, False, "rm")
    for j, (a, r) in enumerate(zip((left, right), rows, strict=True)):
        x = 335+j*610
        p.box(x-295, 158, 590, 472, "white", 12)
        p.text(x-264, 187, a, 24, COLORS[j], True)
        p.text(x+264, 187, f'Episode {r["episode"]:,}     Target {r["leg"]}     Turn {r["turn"]} of 12',
               16, NOTE, True, "rm")
        feedback = world.signal(*r["b"], r["a"], lights[i])[0]
        for k, (name, frame) in enumerate((("Before", world.draw(*r["b"])), ("Light +1", feedback),
                                           ("After", world.draw(*r["z"])))):
            xx = x-184+k*184
            p.text(xx, 222, name, 17, NOTE, True, "mm")
            p.tile(xx-80, 242, 160, frame)
        changed = r["p"] != r["a"]
        p.text(x-265, 434, f'Proposed {r["p"]}    →    Played {r["a"]}', 20, RUST if changed else INK, True)
        p.text(x+265, 434, event(r), 18, COLORS[j], True, "rm")
        for k, label in enumerate(("Brightness", "Familiarity", "Final score")):
            p.text(x-268, 519+37*k, label, 17, NOTE, k == 2)
        for k, code in enumerate(COMMANDS):
            xx = x-99+k*81
            selected = r["a"] == code
            p.box(xx-39, 466, 78, 147, MINT if selected else PALE, 6)
            p.text(xx, 485, code, 17, COLORS[j] if selected else INK, True, "mm")
            mean, visits = r["means"][k], r["visits"][k]
            for h, value in enumerate((mean, visits, mean-ALPHA[a]*visits)):
                p.text(xx, 519+37*h, f"{value:.3f}", 16, RUST if h == 1 and visits else INK,
                       selected or h == 2, "mm")
    p.text(40, 661, "Only the right side subtracts 0.18 × familiarity. Green marks the winning score. Light +1 is the first feedback frame.", 17, NOTE)
    p.text(40, 693, "Each visit to a remembered destination contributes 1 initially and 0.5 after four turns. Displayed values are rounded.", 17, NOTE)
    return p


def sequence(d, live, lights, pages):
    yield pages[0], 16*cm.FPS
    for story in stories(d):
        _, arm, lo, hi = story
        events = d["arms"][arm]["live"]
        for t in range(lo, hi+1):
            count = 3 if t in (lo, events["first_override"], events["first_discounted"]) else 1
            yield scene(d, live, lights, story, t), count*cm.FPS
    yield pages[1], 16*cm.FPS


def render(out, parent, loops):
    d, live, frozen = collect(out, parent, loops)
    lights = world.lights(END, 43402)[START:]
    pages = summary_page(d), stages(d)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    cm.chart(pages, out/"images/accuracy.png")
    dashboard(out, d, live, frozen, lights)
    writer = imageio_ffmpeg.write_frames(str(out/"videos/forecast.mp4"), cm.SIZE, fps=cm.FPS,
                                        codec="libx264", quality=None, macro_block_size=8,
                                        output_params=["-crf", "14", "-preset", "veryfast", "-threads", "2",
                                                       "-movflags", "+faststart"])
    writer.send(None)
    try:
        for p, count in sequence(d, live, lights, pages):
            frame = p.image.tobytes()
            for _ in range(count):
                writer.send(frame)
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--loops", type=Path, required=True)
    render(**vars(parser.parse_args()))
