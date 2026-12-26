"""Task 00462. Compare frozen forecasts on identical inputs, then follow real feedback."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import NOTE, TEXT, save_chart, sheet
import cursorblock_world as game
from cursor_media import FPS, png
from cursortemp_media import video
import eight_media as live
from eight_media import AMBER, BLUE, CHAPTER, MINT, WORDS
from priming_audit import require
from visionloop_objects import classify


DIMS = (64, 64)
ENDPOINTS = (100000, 500000)
# In vm445 the saved forecast array omits the 144 detours between reset and warm starts.
ROUTES = np.r_[0:180, 324:504]
GRID = "#344654"


def load(path):
    with np.load(path, allow_pickle=False) as file:
        return dict(file)


def atlas(frames):
    """Eight native frames across. Keep this independent of display scaling."""
    require(frames.dtype == np.uint8 and frames.shape[-2:] == DIMS, "Invalid frames")
    return png(frames.reshape(-1, 8, *DIMS).transpose(0, 2, 1, 3).reshape(-1, 512))


def activity(data, future, frames, chunk=1000):
    """Separate stationary boards and actual movement, excluding random replacements."""
    n = len(future)
    scored = ~(data["hit"] | data["timeout"])
    moved = data["before"][:, 0] != data["after"][:, 0]

    def read(x):
        return classify(x.reshape(-1, 4, *DIMS)).reshape(n, 36)

    board = (read(future[:, 0]) == read(frames[24:])).all(-1)
    segments = []
    for begin in range(0, n, chunk):
        span = slice(begin, begin+chunk)
        row = dict(first=begin+1, last=min(begin+chunk, n), hits=int(data["hit"][span].sum()),
                   timeouts=int(data["timeout"][span].sum()))
        for key, take in (("moving", moved), ("still", ~moved)):
            eligible = (scored & take)[span]
            row[key] = [int((eligible & board[span]).sum()), int(eligible.sum())]
        require(row["hits"]+row["timeouts"]+row["moving"][1]+row["still"][1] == row["last"]-begin,
                "Unclassified outcome")
        segments.append(row)
    return segments


def sample_stream(data, future, *, split=None, repeated=None):
    frames, events = live.observed(data, future)
    segments = activity(data, future, frames)
    recent = np.flatnonzero(data["hit"][-1000:])
    highlights = live.examples(events, data["timeout"])
    if len(recent):
        focus = len(future)-min(1000, len(future))+int(recent[-1])
        start = min(len(future)-CHAPTER-7, max(0, focus-7))
        highlights.append(("Last hit", start, focus))
    for name, focus in (("Longest repeat", repeated), ("First different action", split)):
        if focus is not None:
            start = min(len(future)-CHAPTER-7, max(0, focus-7))
            highlights.append((name, start, focus))
    # A chart point opens the first 24 predictions in its 1,000-decision interval.
    chapters = [live.chapter(*item, data, events, frames, future) for item in highlights]
    for segment in segments:
        t = segment["first"]-1
        index = next((i for i, c in enumerate(chapters) if c["start"] == t), len(chapters))
        if index == len(chapters):
            chapters.append(live.chapter(f"From {t+1:,}", t, t, data, events, frames, future))
        segment["chapter"] = index
    return chapters, segments, len(highlights)


def clip(c):
    # Seven rows before the forecast atlas. The last slot is unused padding.
    actual = np.concatenate([c["recorded"], np.zeros((1, *DIMS), np.uint8)])
    require(len(actual) == 56, "Incomplete observations")
    images = atlas(np.vstack([actual, c["planned"].reshape(-1, *DIMS)]))
    return dict(images=images, **{k: v for k, v in c.items() if k not in ("recorded", "planned")})


def matched_inputs(probes):
    """Render real history using the supplied command speckles and board after each move."""
    starts = probes["starts"][:180]
    np.testing.assert_array_equal(starts, probes["previous"][:, -1])
    np.testing.assert_array_equal(starts, probes["starts"][324:])
    dark = np.stack([game.draw(*s) for s in starts])
    history = np.empty((len(dark), 24, *DIMS), np.uint8)
    for i, j in np.ndindex(history.shape[:2]):
        state = probes["previous"][i, j+1]
        frame = game.draw(*state)
        x = 8+10*int(probes["prior_actions"][i, j])
        frame[4:12, x:x+8] = probes["prior_lights"][i, j]
        history[i, j] = frame
    for pixels, expected in ((history, probes["prior_actions"]), (probes["target"], probes["teacher"])):
        np.testing.assert_array_equal(live.totals(pixels).argmax(-1), expected)
    return history, dark


def endpoint(data, probes):
    f = data["forecast"]
    require(f.shape == (360, 8, *DIMS) and f.dtype == np.uint8, "Expected 180 reset and 180 warm forecasts")
    np.testing.assert_array_equal(probes["starts"], data["starts"])
    tiles = classify(f.reshape(-1, 4, *DIMS)).reshape(360, 8, 36)
    goal = classify(probes["target"].reshape(-1, 4, *DIMS)).reshape(180, 8, 36)
    wrong = (tiles.reshape(2, 180, 8, 36) != goal).sum(-1)
    locations = live.positions(tiles)
    np.testing.assert_array_equal(locations, data["decoded"])
    sums = live.totals(f)
    np.testing.assert_array_equal(sums.argmax(-1), data["predicted"])
    np.testing.assert_array_equal(sums[:, 0], data["totals"][ROUTES, 0])
    return dict(images=f, sums=sums, locations=locations, wrong=wrong.reshape(360, 8), hits=data["hit"][ROUTES])


def matched(probes, endpoints):
    """Order the result rows as reset 100k, reset 500k, warm 100k, warm 500k."""
    history, dark = matched_inputs(probes)
    rows = []
    for i, start in enumerate(probes["starts"][:180]):
        predictions = [(model, j) for j in (i, i+180) for model in endpoints]
        frames = [m["images"][j] for m, j in predictions]
        record = dict(start=start.tolist(), actions=probes["teacher"][i].tolist(),
                      states=probes["future"][i].tolist(),
                      sums=[m["sums"][j].tolist() for m, j in predictions],
                      wrong=[m["wrong"][j].tolist() for m, j in predictions],
                      locations=[m["locations"][j].tolist() for m, j in predictions],
                      hits=[int(m["hits"][j]) for m, j in predictions])
        # Rows 0..2 show moving history, row 3 the demonstration, rows 4..7 predictions,
        # and row 8 a repeated still start with its command strip off.
        record["images"] = atlas(np.vstack([history[i], probes["target"][i], *frames,
                                            np.repeat(dark[i:i+1], 8, axis=0)]))
        rows.append(record)
    return rows


def checkpoint(data, probes):
    """Count all 180 starts, including misses. A two-step prefix needs both pre-click boards."""
    require(np.array_equal(data["starts"], probes["starts"]), "Different frozen probes")
    result = {}
    for key, i, j in (("reset", 0, 0), ("warm", 180, 324)):
        boards = (data["decoded"][i:i+180] == probes["future"]).all(-1)
        commands = data["predicted"][i:i+180] == probes["teacher"]
        eligible = (probes["teacher"][:, :2] != 4).all(-1)
        result[key] = dict(first=int(boards[:, 0].sum()),
                           prefix=int((eligible & (boards & commands)[:, :2].all(-1)).sum()),
                           eligible=int(eligible.sum()), hits=int((data["hit"][j:j+180] > 0).sum()))
    return result


def streams(folders):
    data = [load(path/"play/stream.npz") for path in folders]
    divergence = np.flatnonzero(data[1]["actions"] != data[2]["actions"])
    split = int(divergence[0]) if len(divergence) else None
    lives = []
    for i, (root, values) in enumerate(zip(folders, data, strict=True)):
        predictions = np.load(root/"play/forecasts.npy", allow_pickle=False, mmap_mode="r")
        require(len(predictions) == 12000, "Incomplete life")
        np.testing.assert_array_equal(values["before"][0], data[0]["before"][0])
        np.testing.assert_array_equal(values["lights"], data[0]["lights"])
        actions = values["actions"]
        changes = np.flatnonzero(actions[1:] != actions[:-1])+1
        bounds = np.r_[0, changes, len(actions)]
        longest = int(np.diff(bounds).argmax())
        duration = int(bounds[longest+1]-bounds[longest])
        repeated = int(bounds[longest])
        chapters, intervals, count = sample_stream(values, predictions, split=split if i else None,
                                                   repeated=repeated)
        lives.append(dict(chapters=chapters, intervals=intervals, highlights=count,
                          repeat=duration, repeated=WORDS[actions[repeated]], first=repeated+1))
    return lives


def collect(out, parent):
    lives = streams([out, out/"control", parent])
    probes = load(parent/"eval/probes.npz")
    ends, curve = [], []
    for tick in range(ENDPOINTS[0], ENDPOINTS[-1]+1, 50000):
        raw = load(out/f"eval/demo_{tick}.npz")
        curve.append(dict(tick=tick, **checkpoint(raw, probes)))
        if tick in ENDPOINTS:
            ends.append(endpoint(raw, probes))
    return lives, probes, ends, curve


def dashboard(lives, rows, curve):
    # Identical windows occur when two events are close to the beginning or end of play.
    # Store the pixels once per window, even when several buttons can reach it.
    banks, serial = [], []
    for run in lives:
        starts, records = {}, []
        for c in run["chapters"]:
            origin = c["start"]
            if origin not in starts:
                encoded = clip(c)
                starts[origin] = dict(encoded, images=len(banks))
                banks.append(encoded["images"])
            records.append(dict(starts[origin], name=c["name"], focus=c["focus"]))
        serial.append(dict(run, chapters=records))
    payload = dict(lives=serial, banks=banks, routes=rows, curve=curve, words=WORDS, length=CHAPTER)
    page = Path(__file__).with_suffix(".html").read_text()
    require(page.count("__PAYLOAD__") == 1, "Missing viewer data")
    return page.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":")))


def longest(probes):
    c, g, _ = probes["starts"][:180].T.astype(int)
    distance = np.abs(c//6-g//6)+np.abs(c % 6-g % 6)
    return int(distance.argmax())


def still(probes, ends, curve):
    """A chart of the entire run, above the first four moves on the longest held route."""
    p = sheet((960, 942))
    p.text(32, 30, "VM 00447    /    MATCHED STARTS", 15, MINT, True)
    p.text(928, 30, "24 moving frames    /    Frozen tests", 15, NOTE, True, "rm")
    p.text(32, 76, "How much does longer teaching help?", 29, TEXT, True)
    p.text(32, 113, "Each column tests the same starts. Clicks allow 12 decisions with real feedback.", 16, NOTE)
    p.text(32, 156, "Demo ticks", 15, NOTE, True)
    for i, point in enumerate(curve):
        p.text(321+72*i, 156, f'{point["tick"]//1000}k', 15, TEXT, True, "mm")
    eligible = curve[0]["warm"]["eligible"]
    for j, (label, key, total, tint) in enumerate((("Clicked target", "hits", 180, MINT),
                                                  ("First board", "first", 180, BLUE),
                                                  ("First two moves¹", "prefix", eligible, AMBER))):
        y = 195+42*j
        p.text(32, y, label, 16, tint, True)
        p.text(272, y, f"of {total}", 15, NOTE, False, "rm")
        for i, point in enumerate(curve):
            value = point["warm"][key]
            mid = 321+72*i
            p.box(mid-31, y+12, 62, 3, GRID)
            if value:
                p.box(mid-31, y+12, max(1, round(62*value/total)), 3, tint)
            p.text(mid, y-3, str(value), 16, TEXT, True, "mm")
    p.text(32, 323, "¹ Both commands and boards must match. Random target changes end the comparison.", 15, NOTE)
    p.box(32, 347, 896, 1, GRID)
    i = longest(probes)
    c, g, b = map(live.coordinate, probes["starts"][i])
    p.text(32, 382, f"Start {i+1}   ·   {c} → {g}   ·   Obstacle {b}", 20, TEXT, True)
    p.text(928, 382, "Longest held route", 16, NOTE, False, "rm")
    p.text(32, 415, "The same 24 inputs produced both forecasts. The last row shows the demonstrated route.", 16, NOTE)
    for row, (name, images, tint) in enumerate((("100k", ends[0]["images"][180+i], AMBER),
                                                ("500k", ends[1]["images"][180+i], BLUE),
                                                ("Demo", probes["target"][i], MINT))):
        top = 452+159*row
        p.text(32, top+50, name, 22, tint, True)
        p.text(32, top+80, "Observed" if row == 2 else "Forecast", 16, NOTE)
        for t, command in enumerate(live.totals(images).argmax(-1)[:4]):
            x = 192+194*t
            p.tile(x, top, 128, images[t])
            p.text(x+64, top+142, f"+{t+1}   {WORDS[command]}", 15, tint, True, "mm")
    return p


def segment_frame(c, t, interval):
    """One issued eight-frame forecast above the actual sequence after fresh decisions."""
    p = sheet((1280, 720))
    i = c["start"]+t+1
    p.text(28, 30, "VM 00447    /    FROZEN PLAY    /    500K", 17, MINT, True)
    p.text(1252, 30, f'{c["name"]}    /    Decision {i:,} of 12,000', 17, NOTE, True, "rm")
    p.text(28, 74, "Execute +1, then forecast again", 28, TEXT, True)
    p.text(1252, 74, f'{WORDS[c["actions"][t]]}    ·    {live.transition(c, t)}', 21, MINT, True, "rm")
    p.text(28, 151, "Forecast", 19, BLUE, True)
    p.text(28, 180, "All at once", 15, NOTE)
    p.text(28, 333, "Actual", 19, MINT, True)
    p.text(28, 362, "Real play", 15, NOTE)
    p.box(146, 98, 136, 407, "#183a36", 8)
    choices = np.argmax(c["sums"][t], axis=-1)
    for j, a in enumerate(choices):
        x = 150+138*j+(6 if j >= 4 else 0)
        p.text(x+64, 119, f"+{j+1}" if j else "+1   PLAY", 16, NOTE if j else MINT, True, "mm")
        p.tile(x, 137, 128, c["planned"][t, j])
        p.text(x+64, 282, WORDS[a], 17, BLUE, True, "mm")
        p.tile(x, 305, 128, c["recorded"][24+t+j])
        p.text(x+64, 452, WORDS[c["actions"][t+j]], 17, MINT, True, "mm")
        note, color = live.status(c, t, j)
        p.text(x+64, 482, note, 15, color, True, "mm")
    p.box(697, 108, 1, 385, GRID)
    p.box(28, 512, 1224, 1, GRID)
    p.tile(28, 548, 128, c["recorded"][t+23])
    p.text(177, 563, "Last input", 17, TEXT, True)
    before = c["states"][t]
    for j, (title, cell) in enumerate(zip(("Cursor", "Target", "Block"), before, strict=True)):
        p.text(177, 596+30*j, f"{title}  {live.coordinate(cell)}", 15, NOTE)
    p.text(337, 560, f'Decisions {interval["first"]:,} – {interval["last"]:,}', 18, TEXT, True)
    p.text(337, 596, f'{interval["hits"]} hits   ·   {interval["timeouts"]} timeouts', 16, NOTE)
    p.text(337, 627, "Exact next board, excluding refreshes", 15, NOTE)
    for j, (label, key) in enumerate((("Moved", "moving"), ("Stayed", "still"))):
        good, n = interval[key]
        p.text(337+178*j, 658, f"{label}  {good} / {n}" if n else label+"  —", 16, BLUE, True)
    p.text(750, 560, "Reading the comparison", 18, TEXT, True)
    p.text(750, 596, "Cell counts show how many board cells differ.", 16, NOTE)
    p.text(750, 627, "Replanned means the later action changed.", 16, NOTE)
    p.text(750, 658, "A hit or timeout starts a new scene.", 16, NOTE)
    return p


def render(out, parent):
    lives, probes, ends, curve = collect(out, parent)
    frozen = lives[0]
    chapters, intervals = frozen["chapters"], frozen["intervals"]
    rows = matched(probes, ends)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    (out/"comparison.html").write_text(dashboard(lives, rows, curve))
    save_chart(still(probes, ends, curve).image, out/"images/accuracy.png")
    frames = ((segment_frame(c, t, intervals[(c["start"]+t)//1000]), delay)
              for c, t, delay in live.movie(chapters[:frozen["highlights"]]))
    video(out, frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "parent"):
        parser.add_argument("--"+key, type=Path, required=True)
    render(**vars(parser.parse_args()))
