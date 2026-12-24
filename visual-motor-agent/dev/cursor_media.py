"""Task 00422. Inspect decisions from saved command pixels and the actual simulator states."""
import argparse
import base64
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cursor_scores import outcomes
from cursor_train import SAVES as TICKS
from cursor_world import COMMANDS, distance, draw, move, teacher
from priming_audit import require
from world.printed_world import ALPHABET, BACKGROUND, glyphs
from world.printed_glyphs import INK as GLYPH_INK


BOUNDARIES = (0, 100000, 200000, 300000, 300500)
GROUPS = {"held": (0, 180), "seen": (180, 360), "click": (360, 396)}
DIRECTIONS = dict(U="Up", D="Down", L="Left", R="Right", C="Click")
LABELS = ("Held out", "Training eligible", "Click ready")
PAPER, INK, NOTE = "#f6f6ef", "#152f2e", "#4d6462"
PINE, BLUE, RUST, GOLD = "#106859", "#285e95", "#a63e21", "#ffcc78"
MINT, PEACH, PALE = "#dfefe8", "#fbe9df", "#e4ebed"
SIZE, FPS = (1280, 720), 12


def phase(t):
    if not t:
        return "Before training"
    if t <= 100000:
        return f"{t:,} demonstrations"
    if t <= 200000:
        return f"{t-100000:,} Discs updates"
    if t <= 300000:
        return f"{t-200000:,} Breakout updates"
    return f"{t-300000:,} new demonstrations"


def png(pixels):
    output = BytesIO()
    Image.fromarray(pixels).save(output, "PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


def votes(tiles):
    """Decode each of the four actual predictions, including blank and disallowed votes."""
    templates = np.vstack((glyphs(16).reshape(-1, 256), np.full((1, 256), BACKGROUND))).astype(np.float64)
    labels = np.array([ch if ch in COMMANDS else "?" for ch in ALPHABET]+["?"])
    raw = tiles.reshape(-1, 256)
    result = np.empty(len(raw), "U1")
    for i in range(0, len(raw), 4096):
        a = raw[i:i+4096].astype(np.float64)
        errors = (a*a).sum(1)[:, None]+(templates*templates).sum(1)-2*a@templates.T
        best = errors.min(1)
        clear = (best <= (.20*(GLYPH_INK-BACKGROUND)*16)**2) & ((errors == best[:, None]).sum(1) == 1)
        result[i:i+len(a)] = np.where(clear, labels[errors.argmin(1)], "?")
    return result.reshape(tiles.shape[:-2])


def decision(read):
    return next((ch for ch in COMMANDS if read.count(ch) >= 3), "?")


def scripted(start):
    """Independent, horizontal-first illustration on exactly the selected test layout."""
    cursor, target, second = map(int, start)
    boards, actions = [[cursor, target]], ""
    hit = [0, 0]
    for i in range(24):
        action = teacher(cursor, target)
        actions += action
        cursor = move(cursor, action)
        if action == "C":
            done = bool(hit[0]) or second < 0
            hit[int(bool(hit[0]))] = i+1
            if not done:
                target = second
            boards.append([cursor, target])
            if done:
                break
        else:
            boards.append([cursor, target])
    tile = np.stack([draw(*b, ch)[:16, :16] for b, ch in zip(boards[:-1], actions, strict=True)])
    return dict(a=actions, v="".join(ch*4 for ch in actions), b=boards, hit=hit,
                pixels=np.repeat(tile[:, None], 4, axis=1))


def trial(start, commands, boards, hits, pixels, reads):
    """Check that each displayed transition follows its recorded vote, including timeouts."""
    actions = commands.tobytes().rstrip(b"\0").decode("ascii")
    n = len(actions)
    first, second = map(int, hits)
    clicked = int(start[2]) < 0
    require(n == (1 if clicked else second or first+12) and 0 < n <= 24, "Unexpected episode length")
    states = boards[:n+1].tolist()
    require(states[0] == start[:2].tolist() and np.all((boards[:n+1] >= 0) & (boards[:n+1] < 36)),
            "Invalid initial or terminal board")
    actual = []
    text = "".join(reads[:n].ravel())
    for i, action in enumerate(actions):
        before, target = states[i]
        require(action == decision(text[4*i:4*i+4]), "Command differs from letter votes")
        if before == target and action == "C":
            actual.append(i+1)
            if len(actual) == 1 and not clicked:
                target = int(start[2])
        require(states[i+1] == [move(before, action), target], "Incorrect simulator transition")
    require(actual == [h for h in (first, second) if h], "Click timing mismatch")
    return dict(a=actions, v=text, b=states, hit=[first, second], pixels=pixels[:n].copy())


def collect(out):
    checks, runs = {}, {}
    layouts = None
    for t in TICKS:
        checks[t] = json.loads((out/f"test_{t}.json").read_text())
        require(checks[t]["tick"] == t, "Unexpected test checkpoint")
        with np.load(out/"forecasts"/f"{t}.npz", allow_pickle=False) as f:
            starts, pixels, actions = f["starts"], f["glyphs"], f["actions"]
            boards, hits = f["boards"], f["hit"]
            examples, images = f["examples"], f["forecasts"]
        if layouts is None:
            layouts = starts
        require(starts.shape == (396, 3) and np.array_equal(layouts, starts), "Changed starting layouts")
        require(pixels.dtype == np.uint8 and pixels.shape == (396, 24, 4, 16, 16)
                and actions.shape == (396, 24) and actions.dtype == "S1" and boards.shape == (396, 25, 2)
                and hits.shape == (396, 2), "Wrong cursor archive")
        reads = votes(pixels)
        rows = [trial(*row) for row in zip(starts, actions, boards, hits, pixels, reads, strict=True)]
        for key, (a, b) in GROUPS.items():
            score = checks[t][key]
            require(score["n"] == b-a and score["hit"] == int(np.count_nonzero(hits[a:b, 0])),
                    "Inconsistent click totals")
            if key != "click":
                require(score["second"] == int(np.count_nonzero(hits[a:b, 1])), "Incorrect second clicks")
        for idx, frames in zip(examples, images, strict=True):
            row = rows[idx]
            chosen = frames[:len(row["a"])]
            require(chosen.shape == (len(row["a"]), 8, 64, 64) and chosen.dtype == np.uint8
                    and np.array_equal(chosen[:, :4, :16, :16], row["pixels"]), "Full frames disagree with votes")
            row["full"] = chosen.copy()
        runs[t] = rows
    return layouts, checks, runs


def rates(checks, t, group="held", key="hit"):
    row = checks[t][group]
    return 100*row[key]/row["n"]


def outcome(checks):
    answer = outcomes(checks)
    return dict(acquired=answer["acquired"], retained=answer["retained"],
                recovery=answer["within_five_at"], drop=answer["loss_points"])


def packed(row):
    """One lossless image strip per trajectory. No substitute pixels for unsaved full frames."""
    result = {k: row[k] for k in ("a", "b", "v", "hit")}
    for field, side in (("pixels", 16), ("full", 64)):
        if field in row:
            data = row[field].transpose(0, 2, 1, 3).reshape(len(row["a"])*side, -1)
            result[field] = png(data)
    return result


def dashboard(out, layouts, checks, runs):
    # x selects cursor, y selects target. Canvas crops a true 64 × 64 simulator board.
    atlas = np.vstack([np.hstack([draw(c, t) for c in range(36)]) for t in range(36)])
    stamps = np.hstack([draw(0, 1, ch)[:16, :16] for ch in COMMANDS])
    obj = dict(ticks=TICKS, names=[phase(t) for t in TICKS], checks=checks, groups=GROUPS,
               starts=layouts.tolist(), commands=COMMANDS, atlas=png(atlas), stamps=png(stamps),
               outcome=outcome(checks), teacher=[packed(scripted(start)) for start in layouts],
               runs={t: [packed(row) for row in rows] for t, rows in runs.items()})
    template = Path(__file__).with_name("cursor_media.html").read_text()
    require(template.count("__DATA__") == 1, "Missing viewer data field")
    payload = json.dumps(obj, allow_nan=False, separators=(",", ":"))
    (out/"comparison.html").write_text(template.replace("__DATA__", payload))


@lru_cache(maxsize=48)
def font(size, bold):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(name, size)


class Page:
    """720p video masters and a scaled two-panel report figure."""
    def __init__(self):
        self.image = Image.new("RGB", SIZE, PAPER)
        self.pen = ImageDraw.Draw(self.image)

    def text(self, x, y, text, size=19, color=INK, bold=False, anchor="lm"):
        self.pen.text((x, y), text, fill=color, font=font(size, bold), anchor=anchor)

    def box(self, x, y, w, h, color, radius=0):
        self.pen.rounded_rectangle((x, y, x+w, y+h), radius, color)

    def tile(self, x, y, side, pixels):
        tile = Image.fromarray(pixels).resize((side, side), Image.Resampling.NEAREST)
        self.image.paste(tile, (x, y))

    def header(self, title, right):
        self.text(40, 34, "VM 00407     /     CURSOR WORLD", 18, PINE, True)
        self.text(1240, 34, right, 18, NOTE, True, "rm")
        self.text(40, 87, title, 34, INK, True)


def overview(checks):
    p = Page()
    p.header("Can a predicted letter control the cursor?", "One predictor   •   19 frozen checks")
    p.text(40, 139, "First ring clicked within 12 decisions", 21, INK, True)
    for j, (key, color) in enumerate((("Held out", PINE), ("Training eligible", BLUE))):
        x = 830+j*179
        p.box(x, 134, 21, 9, color)
        p.text(x+30, 139, key, 18, color, True)

    def x(i):
        return 136+59*i

    def y(value):
        return 353-1.32*value

    for i, n, label, fill in ((0, 11, "Cursor practice", MINT), (11, 5, "Time away", PEACH), (16, 3, "Return", PALE)):
        p.box(x(i)-28, 173, n*59-3, 221, fill, 9)
        p.text(x(i)+(n-1)*29.5, 193, label, 18, INK, True, "mm")
    for level in (0, 25, 50, 75, 100):
        p.box(109, y(level), 1114, 1, "#cad8d3")
        p.text(96, y(level), f"{level}%", 15, NOTE, False, "rm")
    labels = ("0", "32", "100", "500", "2k", "6k", "12k", "24k", "48k", "75k", "100k",
              "32", "500", "10k", "100k", "200k", "32", "100", "500")
    for j, label in enumerate(labels):
        p.text(x(j), 375, label, 15, NOTE, True, "mm")
    for group, color in (("seen", BLUE), ("held", PINE)):
        points = [(x(j), y(rates(checks, t, group))) for j, t in enumerate(TICKS)]
        p.pen.line(points, fill=color, width=3, joint="curve")
        for xx, yy in points:
            marker = p.pen.ellipse if group == "held" else p.pen.rectangle
            r = 5 if group == "held" else 7
            marker((xx-r, yy-r, xx+r, yy+r), color, "white")
    p.text(40, 419, "Labels count updates within each phase. Points are evenly spaced by check. Each group has 180 starts.", 18, NOTE)
    columns = (47, 424, 549, 690, 828, 961, 1092, 1224)
    headings = ("Training so far", "Readable", "Closer", "Reached", "Clicked", "Shortest", "Both", "Eligible")
    for j, (xx, label) in enumerate(zip(columns, headings, strict=True)):
        p.text(xx, 459, label, 17, NOTE, True, "rm" if j else "lm")
    labels = ("Before practice", "100k demonstrations", "+100k Discs", "+100k Breakout", "+500 demonstrations")
    for i, (t, label) in enumerate(zip(BOUNDARIES, labels, strict=True)):
        yy = 492+i*35
        p.box(35, yy-15, 1210, 30, MINT if t == 100000 else PEACH if t == 300000 else "white", 5)
        p.text(47, yy, label, 18, INK, True)
        fields = [rates(checks, t, key=k) for k in ("readable", "closer", "reached", "hit", "shortest", "second")]
        for j, score in enumerate((*fields, rates(checks, t, "seen"))):
            p.text(columns[j+1], yy, f"{score:.1f}%", 18, PINE if j == 3 else BLUE if j == 6 else INK, True, "rm")
    p.text(40, 679, "All columns use held-out starts except Eligible, which reports first clicks on matched training-eligible layouts.", 18, NOTE)
    return p


def transfer(checks, runs):
    p = Page()
    p.header("What changed after two other worlds?", "First click   •   Held-out starts")
    result = outcome(checks)
    if not result["acquired"]:
        note = "The 100k run missed the acquisition threshold. Retention and recovery remain untested."
    else:
        status = "met" if result["retained"] else "missed"
        note = f'The predictor {status} the retention threshold. First-click accuracy fell by {result["drop"]:.1f} points.'
        if result["drop"] < 0:
            note = f'The predictor {status} the retention threshold. First-click accuracy rose by {-result["drop"]:.1f} points.'
    p.text(40, 141, note, 20, INK, True)
    stages = ((0, 100000), (300000, 300500))
    for j, (start, end) in enumerate(stages):
        xx = 40+j*607
        p.box(xx, 174, 590, 217, "white", 16)
        p.text(xx+22, 207, ("Initial practice", "Return practice")[j], 22, PINE, True)
        for i, offset in enumerate((0, 32, 100, 500)):
            yy = 247+i*38
            value = rates(checks, start+offset)
            p.text(xx+22, yy, f"+{offset}", 18, NOTE, True)
            p.box(xx+100, yy-8, 359, 16, PALE, 5)
            if value:
                p.box(xx+100, yy-8, round(value*3.59), 16, PINE, 5)
            p.text(xx+561, yy, f"{value:.1f}%", 19, INK, True, "rm")
    p.text(40, 429, "The two 500-step blocks use different demonstrations. A return score can reflect fast relearning.", 18, NOTE)
    p.text(40, 481, "First decision   /   held-out start 1", 20, INK, True)
    for j, t in enumerate(BOUNDARIES):
        row = runs[t][0]
        xx = 40+j*244
        p.box(xx, 509, 228, 132, "white", 11)
        p.text(xx+114, 531, ("Start", "Taught", "After Discs", "After Breakout", "After return")[j],
               16, NOTE, True, "mm")
        for k in range(4):
            p.tile(xx+15+51*k, 550, 46, row["pixels"][0, k])
        ch = row["a"][0]
        p.text(xx+114, 619, DIRECTIONS.get(ch, "No vote"), 18, PINE if ch != "?" else RUST, True, "mm")
    p.text(40, 678, "Each square shows the recorded 16 × 16 command tile. Three of four clear letters must agree.", 18, NOTE)
    return p


def chart(pages, path):
    combined = Image.new("RGB", (960, 540*len(pages)))
    for i, page in enumerate(pages):
        combined.paste(page.image.resize((960, 540), Image.Resampling.LANCZOS), (0, 540*i))
    for colors in (192, 144, 96, 64, 48):
        combined.quantize(colors, dither=Image.Dither.NONE).save(path, optimize=True)
        if path.stat().st_size <= 200000:
            return
    raise ValueError("Oversized cursor chart")


def event(row, i):
    cursor, target = row["b"][i]
    after, _ = row["b"][i+1]
    ch = row["a"][i]
    if i+1 in row["hit"]:
        return ("First ring clicked" if i+1 == row["hit"][0] else "Both rings clicked"), PINE
    if i+1 == len(row["a"]):
        return "Time ran out", RUST
    if ch == "?":
        return "No clear vote", RUST
    if ch == "C":
        return "Click missed", RUST
    if after == cursor:
        return "Blocked at edge", RUST
    if after == target:
        return "Ready to click", PINE
    if distance(after, target) < distance(cursor, target):
        return "Moved closer", PINE
    return "Moved away", RUST


def scene(row, i, tick, checks, start=0, limit=None):
    """Keep the recorded before and after boards separate from the four predicted tiles."""
    p = Page()
    demo = tick is None
    title = "Scripted teacher" if demo else phase(tick)
    pos = row["hit"][0]
    second = pos > 0 and i >= pos
    current = i+1-(pos if second else 0)
    p.header(title, f"Held-out start {start+1}   •   Ring {1+second} of 2   •   Step {current} of 12")
    if demo:
        description = "The teacher moves horizontally first. Each correct click needs a separate command."
    else:
        hits = checks[tick]["held"]["hit"]
        description = f"Update {tick:,}     /     {hits} of 180 held-out starts clicked the first ring in time"
    p.text(40, 134, description, 20, NOTE)
    p.box(39, 173, 377, 414, "#141d1c", 18)
    p.box(864, 173, 377, 414, "#141d1c", 18)
    p.box(434, 173, 412, 414, "white", 18)
    for j, (x, label) in enumerate(((228, "01    Last input"), (640, "02    Teacher signal" if demo else "02    Four predictions"),
                                    (1053, "03    Real outcome"))):
        p.text(x, 206, label, 20, PINE if j == 1 else "white", True, "mm")
    for x, state in ((68, row["b"][i]), (893, row["b"][i+1])):
        p.tile(x, 237, 320, draw(*state))
    for j, tile in enumerate(row["pixels"][i]):
        x = 457+94*j
        p.text(x+41, 261, f"+{j+1}", 17, NOTE, True, "mm")
        p.tile(x, 283, 82, tile)
        vote = row["v"][4*i+j]
        p.text(x+41, 394, vote, 25, PINE if vote != "?" else RUST, True, "mm")
    outcome_text, color = event(row, i)
    ch = row["a"][i]
    p.box(454, 438, 372, 68, MINT if color == PINE else PEACH, 12)
    p.text(640, 472, f"{ch}    {DIRECTIONS[ch]}" if ch in COMMANDS else "No action", 27, color, True, "mm")
    p.text(640, 545, outcome_text, 21, color, True, "mm")
    p.text(40, 627, "+  Cursor       ○  Target       C  Click", 18, INK, True)
    p.text(1240, 627, "Each action costs one step. Three matching tiles are required.", 18, NOTE, False, "rm")
    footer = "The reference script is separate from the predictor. Only the first four predicted letters can cause an action."
    if not demo:
        n = min(len(row["a"]), limit or len(row["a"]))
        footer = f"Showing {n} of {len(row['a'])} decisions on this start. Training gaps vary between saved checks."
    p.text(40, 677, footer, 18, NOTE)
    return p


def sequence(layouts, checks, runs, pages):
    # Fixed starts and windows chosen before inspecting their performance.
    demo = scripted(layouts[0])
    for i in range(len(demo["a"])):
        yield scene(demo, i, None, checks), FPS*(3 if not i else 1)
    for tick in TICKS:
        for start in ((0, 1) if tick == 100000 else (0,)):
            row = runs[tick][start]
            limit = 24 if tick in (100000, 300000, 300500) else 2
            for i in range(min(limit, len(row["a"]))):
                yield scene(row, i, tick, checks, start, limit), FPS*(2 if not i or i+1 in row["hit"] else 1)
    for page in pages:
        yield page, 10*FPS


def render(out):
    layouts, checks, runs = collect(out)
    pages = (overview(checks), transfer(checks, runs))
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    chart(pages, out/"images/accuracy.png")
    dashboard(out, layouts, checks, runs)
    writer = imageio_ffmpeg.write_frames(str(out/"videos/forecast.mp4"), SIZE, fps=FPS,
                                        codec="libx264", quality=None, macro_block_size=8,
                                        output_params=["-crf", "14", "-preset", "veryfast", "-threads", "2",
                                                       "-movflags", "+faststart"])
    writer.send(None)
    try:
        for page, hold in sequence(layouts, checks, runs, pages):
            frame = page.image.tobytes()
            for _ in range(hold):
                writer.send(frame)
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
