"""Task 00460. Inspect forecasts issued during play and the subsequent real moves."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import COLORS, NOTE, TEXT, save_chart, sheet
import cursor_world as base
import cursorblock_world as world
from cursor_media import FPS, png
from cursortemp_media import video
from priming_audit import require
import square_world as squares
from visionloop_objects import classify

WORDS = ("Up", "Down", "Left", "Right", "Click")
AMBER, BLUE, MINT = COLORS[1], COLORS[3], COLORS[4]
CHAPTER = 24


def coordinate(k):
    return chr(65+int(k) % 6)+str(1+int(k)//6)


def totals(image):
    return np.stack([image[..., 4:12, x:x+8].sum((-1, -2), dtype=np.int32)
                     for x in squares.X], axis=-1)


def observed(data, future):
    """Rebuild the exact command on the resulting board and verify live transitions."""
    a, lights = data["actions"], data["lights"]
    n = len(a)
    require(future.shape == (n, 8, 64, 64) and future.dtype == np.uint8,
            "Expected eight forecast images per decision")
    require(n >= CHAPTER+7 and a.shape == (n,) and np.all((a >= 0) & (a < 5)),
            "Missing live actions")
    require(lights.shape == (n, 8, 8) and np.all((lights == squares.OFF) | (lights == squares.ON))
            and np.all((lights == squares.ON).sum((1, 2)) == 48), "Invalid speckled lights")
    require(np.array_equal(totals(future[:, 0]).argmax(-1), a), "First forecast differs from play")
    require(np.array_equal(data["after"][:-1], data["before"][1:]), "Broken stream")
    frames = np.empty((24+n, 64, 64), np.uint8)
    frames[:24] = world.draw(*data["before"][0])
    events = []
    age = 0
    for i, (start, end) in enumerate(zip(data["before"], data["after"], strict=True)):
        c, g, b = map(int, start)
        dest, goal, block = map(int, end)
        command = base.COMMANDS[a[i]]
        hit = command == "C" and c == g
        age += 1
        timeout = age == 12 and not hit
        require(hit == data["hit"][i] and timeout == data["timeout"][i], "Refresh clock drift")
        moved = base.move(c, command)
        require(dest == (c if moved == b else moved), "Unexpected cursor position")
        if hit or timeout:
            require(goal != dest and block not in (dest, goal), "Invalid new layout")
            age = 0
        else:
            require((goal, block) == (g, b), "Scene changed without a refresh")
        event = ("Hit" if hit else "Miss" if command == "C" else "Blocked" if moved == b
                 else "Wall" if dest == c else "Move")
        events.append(event)
        frames[i+24] = world.draw(dest, goal, block)
        x = squares.X[a[i]]
        frames[i+24, 4:12, x:x+8] = lights[i]
    require(np.array_equal(totals(frames[24:]).argmax(-1), a), "Bad recorded actions")
    return frames, events


def examples(events, timeouts):
    """Pick windows by stream time and first observed events, never by forecast quality."""
    n = len(events)
    last = n-CHAPTER-7  # Every displayed forecast needs all eight future observations.
    rows = [("Opening", 0, 0), ("Midpoint", last//2, last//2),
            ("Closing", last, last)]
    for label, mask in (("First hit", np.equal(events, "Hit")), ("First collision", np.equal(events, "Blocked")),
                        ("First timeout", timeouts)):
        ids = np.flatnonzero(mask)
        if len(ids):
            t = int(ids[0])
            rows.append((label, min(last, max(0, t-7)), t))
    return rows


def labels(images):
    return classify(images.reshape(-1, 4, 64, 64)).reshape(CHAPTER, 8, 36)


def positions(tiles):
    """Label missing, duplicate and ambiguous objects explicitly in the magnifier."""
    def locate(mask):
        count = mask.sum(-1)
        return np.where(count == 1, mask.argmax(-1), np.where(count > 1, -2, -1))

    result = np.stack([locate((tiles == 1) | (tiles == 3)), locate((tiles == 2) | (tiles == 3)),
                       locate(tiles == 4)], -1)
    result[(tiles == 5).any(-1)] = -3
    return result


def chapter(name, start, focus, data, events, frames, future):
    """Include 24 previous frames, then the factual sequence through the final horizon."""
    span = slice(start, start+CHAPTER+7)
    recorded = frames[start:start+24+CHAPTER+7]
    planned = future[start:start+CHAPTER]
    calls = totals(planned)
    assembled = np.stack([recorded[i+24:i+32] for i in range(CHAPTER)])
    tiles = labels(planned)
    wrong = (tiles != labels(assembled)).sum(-1)
    return dict(name=name, start=start, focus=focus-start,
                states=[data["before"][start].tolist(), *data["after"][span].tolist()],
                actions=data["actions"][span].tolist(), events=events[span],
                timeout=data["timeout"][span].tolist(),
                sums=calls.tolist(), wrong=wrong.tolist(), locations=positions(tiles).tolist(),
                recorded=recorded, planned=planned)


def collect(out):
    with np.load(out/"play/stream.npz", allow_pickle=False) as stream:
        data = {k: stream[k] for k in ("before", "after", "actions", "lights", "hit", "timeout")}
    future = np.load(out/"play/forecasts.npy", allow_pickle=False, mmap_mode="r")
    frames, events = observed(data, future)
    return [chapter(*row, data, events, frames, future) for row in examples(events, data["timeout"])]


def dashboard(chapters):
    rows = []
    for c in chapters:
        # Keep consecutively logged frames only once. Each forecast occupies one atlas row.
        actual = png(c["recorded"].reshape(-1, 64))
        forecast = png(c["planned"].transpose(0, 2, 1, 3).reshape(-1, 512))
        metadata = {k: v for k, v in c.items() if k not in ("recorded", "planned")}
        rows.append(dict(metadata, actual=actual, forecast=forecast))
    page = Path(__file__).with_suffix(".html").read_text()
    require(page.count("__PAYLOAD__") == 1, "Bad viewer template")
    payload = dict(chapters=rows, words=WORDS, count=CHAPTER)
    return page.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":")))


def transition(c, i):
    a, b = c["states"][i:i+2]
    event = c["events"][i]
    if event == "Hit":
        return f"Hit at {coordinate(a[0])}   ·   New target {coordinate(b[1])}"
    if c["timeout"][i]:
        return f"Timeout   ·   New target {coordinate(b[1])}"
    if event == "Blocked":
        return f"Blocked at {coordinate(a[2])}"
    if event == "Wall":
        return "At the wall"
    if event == "Miss":
        return "Missed click"
    return f"Cursor {coordinate(a[0])} → {coordinate(b[0])}"


def status(c, t, j):
    """Flag random refreshes before comparing the actual command and board."""
    r = t+j
    if any(e == "Hit" for e in c["events"][t:r+1]) or any(c["timeout"][t:r+1]):
        return "New scene", NOTE
    if np.argmax(c["sums"][t][j]) != c["actions"][r]:
        return "Replanned", AMBER
    wrong = c["wrong"][t][j]
    return (f"{wrong} cell"+("s" if wrong > 1 else ""), AMBER) if wrong else ("Match", MINT)


def scene(c, t):
    p = sheet((1280, 720))
    p.text(30, 31, "VM 00445   /   LIVE PLAY", 17, MINT, True)
    p.text(1250, 31, f'{c["name"]}    /    Decision {c["start"]+t+1:,}', 17, NOTE, True, "rm")
    p.text(30, 76, "Forecast eight moves, execute one", 28, TEXT, True)
    p.text(1250, 76, f'{WORDS[c["actions"][t]]}    ·    {transition(c, t)}', 21, MINT, True, "rm")
    p.text(30, 148, "Forecast", 19, BLUE, True)
    p.text(30, 178, "Issued now", 15, NOTE)
    p.text(30, 340, "Actual", 19, MINT, True)
    p.text(30, 369, "Real play", 15, NOTE)
    p.box(146, 101, 136, 409, "#1d3b39", 8)
    for j, a in enumerate(np.argmax(c["sums"][t], axis=-1)):
        x = 150+138*j+(6 if j >= 4 else 0)
        p.text(x+64, 121, f"+{j+1}" if j else "+1   PLAY", 16, NOTE if j else MINT, True, "mm")
        p.tile(x, 140, 128, c["planned"][t, j])
        p.text(x+64, 285, WORDS[a], 17, BLUE, True, "mm")
        p.tile(x, 308, 128, c["recorded"][24+t+j])
        action = c["actions"][t+j]
        p.text(x+64, 454, WORDS[action], 17, MINT, True, "mm")
        note, color = status(c, t, j)
        p.text(x+64, 487, note, 15, color, True, "mm")
    p.box(697, 108, 1, 388, "#41505d")
    p.box(30, 519, 1220, 1, "#41505d")
    p.text(30, 550, "24 input frames", 19, TEXT, True)
    p.text(30, 578, "Oldest first, in six groups of four.", 16, NOTE)
    p.text(30, 620, "Replanned means the action changed.", 16, NOTE)
    p.text(30, 648, "A hit or timeout refreshes the scene.", 16, NOTE)
    p.text(30, 676, "Cells show board differences.", 16, NOTE)
    for i, image in enumerate(c["recorded"][t:t+24]):
        x = 412+(i % 12)*68+13*((i % 12)//4)
        y = 537+(i//12)*74
        if i == 23:
            p.box(x-3, y-3, 69, 69, MINT, 2)
        p.tile(x, y, 64, image)
    return p


def still(c, t):
    p = sheet((960, 896))
    p.text(28, 29, "VM 00445   /   LIVE PLAY", 15, MINT, True)
    p.text(932, 29, f'{c["name"]}    /    Decision {c["start"]+t+1:,}', 15, NOTE, True, "rm")
    p.text(28, 74, "One forecast and the eight moves that followed", 28, TEXT, True)
    p.text(28, 111, "Only +1 controls the next move. Later moves use fresh forecasts after each real observation.", 16, NOTE)
    for j, a in enumerate(np.argmax(c["sums"][t], axis=-1)):
        row, col = divmod(j, 4)
        x, y = 182+202*col, 169+362*row
        if not col:
            p.text(28, y+33, "Forecast", 17, BLUE, True)
            p.text(28, y+62, "Issued now", 14, NOTE)
            p.text(28, y+194, "Actual", 17, MINT, True)
            p.text(28, y+223, "Real play", 14, NOTE)
        p.text(x+64, y-20, f"+{j+1}   {WORDS[a]}", 16, BLUE, True, "mm")
        p.tile(x, y, 128, c["planned"][t, j])
        p.tile(x, y+145, 128, c["recorded"][24+t+j])
        p.text(x+64, y+291, WORDS[c["actions"][t+j]], 16, MINT, True, "mm")
    p.text(28, 865, "Each square strip records one action. A successful click or timeout replaces the ring and obstacle.", 16, NOTE)
    return p


def movie(chapters):
    """Show consecutive decisions around each event in time order, with no repeats."""
    scenes = {}
    focus = {c["start"]+c["focus"] for c in chapters}
    for c in chapters:
        start = CHAPTER-12 if c["name"] == "Closing" else min(CHAPTER-12, max(0, c["focus"]-7))
        for t in range(start, start+12):
            scenes.setdefault(c["start"]+t, (c, t))
    previous = -2
    for tick, (c, t) in sorted(scenes.items()):
        seconds = 2 if tick in focus or tick != previous+1 else 1
        yield c, t, FPS*seconds
        previous = tick


def render(out):
    chapters = collect(out)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    (out/"comparison.html").write_text(dashboard(chapters))
    sample = next((c for c in chapters if c["name"] == "First hit"), chapters[0])
    save_chart(still(sample, max(0, sample["focus"]-4)).image, out/"images/accuracy.png")
    video(out, ((scene(c, t), count) for c, t, count in movie(chapters)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(**vars(parser.parse_args()))
