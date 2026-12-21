"""Tasks 00235 and 00238. Observed switches and forecasts from both three-world banks."""
import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw

from auto_mask_media import tile
from challenge_media import COLORS, ROLES, lamp
import pages_train as T
import printed_read as text
import readme_images as R
from slow_switch import BG, CARD, DIM, GOLD, INK, label
from twenty_media import PANEL, write


NAMES = dict(court="Breakout", discs="Discs", text="Shakespeare")
CUTS = (176000, 178000, 180000, 240000)
SAVES = (180000, 240000, 246000)
TITLES = ("Before the break", "After 60k without text", "After text returns")
SIDE = 96
LIGHTS = 388
LEFT = 72
STEP = 6


class Trace(NamedTuple):
    roles: np.ndarray       # Before each update, one row per tick including warm-up
    verdict: np.ndarray     # Zero-based tick on which the old trio last learns
    winner: np.ndarray      # Best incumbent before applying the latest decision
    replaced: np.ndarray    # ID leaving the team, -1 if the outsider stays out
    after: np.ndarray
    size: int = 20


def trace(folder, end, size=None):
    """Index the original team at its update, including the eight ticks until a verdict."""
    info = folder / "info.json"
    recorded = json.loads(info.read_text())["bank"] if info.exists() else None
    if size is None:
        size = recorded if recorded is not None else 20
    if size not in (4, 20) or (recorded is not None and recorded != size):
        raise ValueError("Expected the recorded bank size of 4 or 20")
    with np.load(folder / f"training_{end}.npz") as f:
        starts, teams = f["starts"], f["ids"]
    with np.load(folder / f"contests_{end}.npz") as f:
        origin, ids, errors, after, swap = (f[k] for k in ("origin", "ids", "errors", "after", "swap"))
    offsets = np.arange(0, end, 500)[:, None]
    np.testing.assert_array_equal(starts, (offsets+np.arange(469)).ravel())
    np.testing.assert_array_equal(origin, (offsets+np.arange(23, 488, 16)).ravel()[1:])
    if (ids.shape != (len(origin), 4) or errors.shape != ids.shape or teams.shape != (len(starts), 3)
            or (ids < 0).any() or (ids >= size).any() or not np.isfinite(errors).all()
            or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any()):
        raise ValueError("Invalid recorded contest")
    # Rank ties by smaller ID. The challenger's error must be strictly more extreme.
    rank = np.lexsort((ids[:, :3], errors[:, :3]), axis=1)
    ranked = np.take_along_axis(ids[:, :3], rank, axis=1)
    best, _, worst = np.take_along_axis(errors[:, :3], rank, axis=1).T
    np.testing.assert_array_equal(swap, np.where(errors[:, 3] < best, 0, np.where(errors[:, 3] > worst, 2, -1)))
    leaving = np.where(swap == 0, ranked[:, 0], ranked[:, 2]).astype(int)
    leaving[swap < 0] = -1
    np.testing.assert_array_equal(np.sort(after), np.sort(np.where(ranked == leaving[:, None], ids[:, 3:4], ranked)))
    verdict = origin+8
    # A new team is effective one tick after a verdict. Episode cuts retain its IDs.
    roles = np.full((end, 4), -1, np.int16)
    roles[31:, :3] = np.vstack((teams[0], after))[verdict.searchsorted(np.arange(31, end))]
    roles[origin[:, None]+np.arange(9), 3] = ids[:, 3:4]
    np.testing.assert_array_equal(roles[origin], ids)
    np.testing.assert_array_equal(roles[starts+31, :3], teams)
    return Trace(roles, verdict, ranked[:, 0], leaving, after, size)


def windows(cache, corpus):
    """Keep contiguous frames on both sides of each world change."""
    previous = None
    for i, (domain, frames) in enumerate(T.stream(cache, 1, corpus)):
        cut = i*500
        if cut in CUTS:
            left, before = previous
            if left == domain:
                raise ValueError("Expected a world change")
            yield cut, left, domain, np.concatenate((before, frames[:SIDE]))
        if cut == CUTS[-1]:
            return
        if cut+500 in CUTS:
            previous = domain, frames[-SIDE:].copy()


def event(d, row, t):
    """Keep the previous verdict visible while the next prediction is pending."""
    k = row.verdict.searchsorted(t, side="right")-1
    if k < 0:
        return
    last = row.verdict[k]
    winner, leaving = row.winner[k], row.replaced[k]
    entrant = row.roles[last, 3]
    label(d, 947, 190, "Latest contest", 19, INK, True)
    label(d, 1234, 190, f"Tick {last:,}", 15, DIM, anchor="rm")
    label(d, 947, 238, f"Best incumbent    ID {winner}", 18, DIM)
    msg = f"ID {entrant} stayed out" if leaving < 0 else f"ID {entrant} replaced ID {leaving}"
    label(d, 947, 285, msg, 19, GOLD if leaving >= 0 else INK, True)
    label(d, 947, 330, "Trio after this decision", 16, DIM)
    for j, value in enumerate(row.after[k]):
        label(d, 947+74*j, 371, str(value), 22, COLORS[j], True)


def four_lamps(d, roles, t, changes):
    """Fixed columns keep each ID in place as its role changes."""
    for i in range(4):
        left = LIGHTS+134*i
        rank = np.flatnonzero(roles == i)
        role = int(rank[0]) if len(rank) else None
        color = COLORS[role] if role is not None else DIM
        d.rounded_rectangle((left, 167, left+115, 282), 9, fill=color if role is not None else CARD)
        label(d, left+58, 225, str(i), 48, BG if role is not None else DIM, True, "mm")
        label(d, left+58, 308, ROLES[role] if role is not None else "Outside", 16, color, True, "mm")
        state = "Idle" if role is None else "Read only" if role == 3 else (
            "Selected" if t % 500 < 31 else "Learning")
        label(d, left+58, 336, state, 16, DIM, anchor="mm")
    label(d, LIGHTS, 385, f"Team changes in view    {changes}", 20, INK, True)


def dashboard(row, cut, before, after, frames, still=None):
    if frames.shape != (2*SIDE, 64, 64) or frames.dtype != np.uint8:
        raise ValueError("Expected a 192-frame switch window")
    base = Image.new("RGB", (1280, 816), BG)
    d = ImageDraw.Draw(base)
    label(d, 24, 34, f"{NAMES[before]}  →  {NAMES[after]}", 28, INK, True)
    label(d, 24, 77, f"Switch {CUTS.index(cut)+1} of 4    /    Seed 1    /    Training frames in order", 18, DIM)
    label(d, 1256, 77, "Text returns after 60k ticks" if cut == 240000 else
          "Text leaves for 60k ticks" if cut == 180000 else "One visit lasts 2,000 ticks", 18, DIM, anchor="rm")
    d.line((24, 104, 1256, 104), fill=CARD, width=2)
    small = row.size == 4
    label(d, LIGHTS, 135, "Four Transformers" if small else "Selected Transformers", 21, INK, True)
    pitch, height = (53, 43) if small else (11, 9)
    for i in range(row.size):
        y = 550+pitch*i
        label(d, LEFT-13, y+height//2+1, str(i), 22 if small else 13, DIM, anchor="rm")
        d.rectangle((LEFT, y, LEFT+STEP*2*SIDE-1, y+height), fill=CARD if i%2 else PANEL)
    if not small:
        for i in range(20):
            lamp(d, LIGHTS, i)
        for i, (role, color) in enumerate(zip(ROLES, COLORS)):
            label(d, 710, 191+62*i, role, 17, color, True)
    # The outgoing trio still learns at the verdict. A swap is visible one tick later.
    changed = set(row.verdict[row.replaced >= 0] + 1) if small else set()
    changes = 0
    d.rounded_rectangle((927, 163, 1255, 404), 7, fill=PANEL)
    for j, name in enumerate((before, after)):
        label(d, LEFT+STEP*SIDE*(j+.5), 523, NAMES[name], 18, INK, True, "mm")
    center = LEFT+STEP*SIDE
    for x, tick in ((LEFT, cut-SIDE), (center, cut), (LEFT+2*STEP*SIDE-1, cut+SIDE-1)):
        label(d, x, 789, f"{tick:,}", 15, DIM, anchor="mm")
    for i, pixels in enumerate(frames):
        t = cut-SIDE+i
        roles = row.roles[t]
        x = LEFT+i*STEP
        for value, color in zip(roles, COLORS):
            if value >= 0:
                y = 550+pitch*int(value)
                d.rectangle((x, y, x+STEP-1, y+height), fill=color)
        if t in changed:
            changes += 1
            d.polygon([(x+3, 757), (x-3, 767), (x+9, 767)], fill=INK)
        im = base.copy()
        pen = ImageDraw.Draw(im)
        im.paste(tile(pixels, 320), (24, 163))
        label(pen, 24, 135, NAMES[before if t < cut else after], 21, GOLD, True)
        label(pen, 1256, 34, f"Tick {t:,}", 28, GOLD, True, "rm")
        if small:
            four_lamps(pen, roles, t, changes)
        else:
            for j, (value, color) in enumerate(zip(roles, COLORS)):
                if value >= 0:
                    lamp(pen, LIGHTS, value, color)
                label(pen, 894, 191+62*j, str(value) if value >= 0 else "—", 21, color, True, "rm")
        event(pen, row, t)
        if t%500 < 31:
            state = f"No update    /    Collecting frames    {t%500+1} of 31"
        else:
            state = f"Three learners    /    Update {t%500-30} of 469"
        label(pen, LIGHTS, 441, state, 19, GOLD if t%500 < 31 else INK, True)
        if roles[3] >= 0:
            delta = row.verdict[row.verdict.searchsorted(t)]-t
            note = f"Verdict at {t+delta:,}" if delta else "Verdict after this update"
            label(pen, 1256, 441, note, 18, COLORS[3], True, "rm")
        note = ("White triangles mark a change of team. Colors also show changes of rank." if small else
                "A challenger predicts without learning. A new ranking takes effect on the next tick.")
        label(pen, LIGHTS, 478, note, 17, DIM)
        pen.line((center, 538, center, 772), fill=GOLD, width=2)
        pen.line((x+STEP, 545, x+STEP, 771), fill=INK, width=2)
        if still and i == len(frames)-1:
            R.fit(im, str(still.absolute()))
        yield np.asarray(im)


def read_world(folder, domain, row):
    """Require identical held-out footage at all three saves and match every sampled frame."""
    is_text = domain == "text"
    fields = ("truth", "model", "clear") if is_text else ("eligible", "held")
    horizons = text.HORIZONS if is_text else (8, 16, 32)
    keys = ("observed", "future", "movie", "ids", "origins", "episodes", *fields)
    data = []
    for tick in SAVES:
        with np.load(folder / f"forecast_{tick}_selected_{domain}.npz") as f:
            a = {k: f[k] for k in keys}
            np.testing.assert_array_equal(f["recordings"], (1001, 3001, 3002, 3003))
            np.testing.assert_array_equal(f["horizons"], horizons)
            np.testing.assert_array_equal(a["ids"], row.roles[tick-1, :3])
            for k, length in (("observed", 24), ("future", 32), ("movie", 32)):
                if a[k].shape != (16, length, 64, 64) or a[k].dtype != np.uint8:
                    raise ValueError(f"Invalid archived {k}")
            np.testing.assert_array_equal(a["movie"][:, np.array(horizons)-1], f["images"][0, :16], strict=True)
        if data:
            for k in ("observed", "future", "origins", "episodes", fields[0]):
                np.testing.assert_array_equal(a[k], data[0][k], strict=True)
        if is_text:
            for j, h in enumerate(horizons):
                ticks = a["origins"][0, :16]+h
                found, clear = text.read(a["movie"][:, h-1], ticks, 16)
                true_ids, _ = text.read(a["future"][:, h-1], ticks, 16)
                for k, values in zip(fields, (true_ids, found, clear)):
                    np.testing.assert_array_equal(a[k][0, :16, j], values)
        elif (a["held"] & ~a["eligible"]).any():
            raise ValueError("An ineligible target was counted as recovered")
        data.append(a)
    return data


def examples(domain, baseline):
    """Use only the origins and real targets to choose two cases before viewing predictions."""
    if domain == "text":
        reset = baseline["origins"][0, :16] % 16 == 15
        letter = ~np.isin(baseline["truth"][0, :16, 0], text.WHITESPACE)
        return [int(np.flatnonzero(mask)[0]) for mask in (letter & ~reset, reset)]
    candidates = np.flatnonzero(baseline["eligible"][0, :16, :, 1].any(1))
    if len(candidates) < 2:
        raise ValueError("Expected two starts with visible targets at +16")
    return [int(candidates[0]), int(candidates[-1])]


def character(code):
    if code == text.BLANK:
        return "Blank"
    ch = text.ALPHABET[code]
    return {" ": "Space", "\n": "Newline"}.get(ch, f"‘{ch}’")


def outcome(domain, data, case, h, panel, dark=True):
    """Read the new cell or the count of recovered objects at a registered horizon."""
    good, bad = (COLORS[0], COLORS[2]) if dark else ("#006956", "#a43d12")
    neutral = DIM if dark else R.MUTED_INK
    a = data[max(0, panel-1)]
    if domain == "text":
        key = 0, case, text.HORIZONS.index(h)
        truth = a["truth"][key]
        if panel == 0:
            return character(truth), neutral
        value = a["model"][key]
        hit = value == truth
        suffix = "Hit" if hit else "Miss"
        if hit and not a["clear"][key]:
            suffix = "Hit, faint"
        return f"{character(value)}    {suffix}", good if hit else bad
    j = (8, 16, 32).index(h)
    eligible = a["eligible"][0, case, :, j].sum()
    if not eligible:
        return "No target", neutral
    if panel == 0:
        return f"{eligible} eligible", neutral
    hits = a["held"][0, case, :, j].sum()
    return f"{hits} of {eligible} found", good if hits == eligible else bad


def team(ids):
    return " · ".join(map(str, ids))


def scene(domain, data, case, sample, size=20):
    a = data[0]
    last = a["origins"][0, case]
    ep = a["episodes"][0, case]
    base = Image.new("RGB", (1280, 752), BG)
    d = ImageDraw.Draw(base)
    label(d, 24, 33, f"Held-out forecasts    /    {NAMES[domain]}", 27, INK, True)
    bank = "Four Transformers    /    " if size == 4 else ""
    label(d, 1256, 33, f"{bank}Sample {sample} of 2    /    Seed 1    /    Learning off", 19, GOLD, True, "rm")
    label(d, 1256, 76, f"Recording 1001    /    Episode {ep}    /    Last observed tick {last}", 17, DIM, anchor="rm")
    for i, title in enumerate(("Actual", *TITLES)):
        x = 24+311*i
        label(d, x+149, 121, title, 20, INK, True, "mm")
        label(d, x+149, 437, "Trio at each save" if not i else f"{SAVES[i-1]//1000}k    /    {team(data[i-1]['ids'])}",
              18, GOLD if i else DIM, True, "mm")
    observed = base.copy()
    d = ImageDraw.Draw(observed)
    for n in range(24):
        frame = a["observed"][case, n]
        observed.paste(tile(frame, 256), (45, 150))
        observed.paste(tile(frame, 96), (42+100*(n%12), 502+100*(n//12)))
        im = observed.copy()
        pen = ImageDraw.Draw(im)
        label(pen, 24, 76, f"Observation {n+1} of 24", 19, INK, True)
        label(pen, 24, 475, "All three teams see the same 24 frames in this order.", 17, INK)
        for i, tick in enumerate(SAVES, 1):
            x = 45+311*i
            pen.rounded_rectangle((x, 150, x+255, 405), 8, fill=PANEL)
            label(pen, x+128, 249, f"{tick//1000}k ticks", 25, INK, True, "mm")
            label(pen, x+128, 298, ("All three worlds", "Moving worlds only", "6k back on text")[i-1],
                  17, DIM, anchor="mm")
        yield from [np.asarray(im)]*(5 if n%4 == 3 else 1)
    d = ImageDraw.Draw(base)
    printed = domain == "text"
    marks = (1, 8, 16, 32) if printed else (8, 16, 32)
    if printed:
        note = "Gold pointers mark the new cell. Its nearest character can match even if the image is faint."
    else:
        target = "the ball" if domain == "court" else "food"
        note = f"We count {target} as found within two pixels of its recorded location. Only eligible targets count."
    label(d, 24, 694, note, 17, DIM)
    label(d, 24, 726, "Each trio predicts eight frames together, then uses its own predictions for the next block.", 17, DIM)
    for j, h in enumerate(marks):
        y = 473+50*j
        for i in range(4):
            x = 24+311*i
            d.rounded_rectangle((x, y, x+298, y+44), 5, fill=PANEL)
        label(d, 39, y+22, f"+{h}", 18, INK, True)
    for h in range(1, 33):
        if h in marks:
            y = 495+50*marks.index(h)
            for i in range(4):
                value, color = outcome(domain, data, case, h, i)
                label(d, 195+311*i, y, value, 18, color, True, "mm")
        im = base.copy()
        pen = ImageDraw.Draw(im)
        label(pen, 24, 76, f"Forecast +{h} of 32    /    Block {(h-1)//8+1} of 4", 19, INK, True)
        frames = (a["future"][case, h-1], *(b["movie"][case, h-1] for b in data))
        for i, frame in enumerate(frames):
            x = 45+311*i
            im.paste(tile(frame, 256), (x, 150))
            if printed:
                r, c = divmod(int(last+h)%16, 4)
                px, py = x+32+64*c, 182+64*r
                pen.polygon([(px-7, 139), (px+7, 139), (px, 148)], fill=GOLD)
                pen.polygon([(x-12, py-7), (x-12, py+7), (x-3, py)], fill=GOLD)
        holds = {1: 9, 8: 3, 16: 4, 32: 4} if printed else {8: 5, 16: 7, 32: 7}
        yield from [np.asarray(im)]*holds.get(h, 1)


def sheet(scenes, path, size=20):
    im = Image.new("RGB", (960, 1250), R.SURFACE)
    d = ImageDraw.Draw(im)
    label(d, 20, 29, "How do the same forecasts change when text returns?", 23, R.INK, True)
    note = ("Four Transformers    /    Seed 1    /    Recording 1001    /    Same 24 frames, learning off." if size == 4 else
            "Seed 1    /    Recording 1001    /    Each trio sees the same 24 frames and predicts without updates.")
    label(d, 20, 62, note, 15, R.MUTED_INK)
    for i, title in enumerate(("Last input", "Actual", "180k", "240k", "246k")):
        x = 110+185*i
        label(d, x, 103, title, 18, R.INK, True, "mm")
        if i >= 2:
            label(d, x, 130, team(scenes[0][1][i-2]["ids"]), 15, R.MUTED_INK, anchor="mm")
    for k, (domain, data, case) in enumerate(scenes):
        y = 192+k*251
        a = data[0]
        h = 1 if domain == "text" else 16
        origin = a["origins"][0, case]
        target = "Ball" if domain == "court" else "Food" if domain == "discs" else (
            "First character on a new page" if origin%16 == 15 else "Next character on this page")
        label(d, 26, y-24, f"{NAMES[domain]}    /    {target} at +{h}", 16, R.INK, True)
        label(d, 934, y-24, f"Episode {a['episodes'][0,case]}    /    Last input {origin}", 14, R.MUTED_INK, anchor="rm")
        frames = (a["observed"][case, -1], a["future"][case, h-1], *(b["movie"][case, h-1] for b in data))
        for i, pixels in enumerate(frames):
            x = 26+185*i
            im.paste(tile(pixels, 168), (x, y))
            if i:
                value, color = outcome(domain, data, case, h, i-1, dark=False)
                label(d, x+84, y+187, value, 15, color, True, "mm")
                if domain == "text":
                    r, c = divmod(int(origin+h)%16, 4)
                    px, py = x+21+42*c, y+21+42*r
                    d.polygon([(px-6, y-10), (px+6, y-10), (px, y-1)], fill="#b54d02")
                    d.polygon([(x-10, py-6), (x-10, py+6), (x-1, py)], fill="#b54d02")
    label(d, 20, 1183, "IDs under each checkpoint identify the three predictors. Text was withheld from 180k through 240k.",
          15, R.INK)
    label(d, 20, 1216, "Arrows point to the newly revealed cell. Motion scores count targets recovered within two pixels.",
          15, R.INK)
    R.fit(im, str(path.absolute()))


def render(out, cache, corpus, size=None):
    folder = out / "Pages_s1"
    row = trace(folder, SAVES[-1], size)
    images, videos = out / "images", out / "videos"
    videos.mkdir(exist_ok=True)
    activity = (im for cut, before, after, frames in windows(cache, corpus)
                for im in dashboard(row, cut, before, after, frames,
                                    images / "activity.png" if cut == 178000 else None))
    write(videos / "activity.mp4", activity, len(CUTS)*SIDE*2)
    samples = []
    for domain in T.DOMAIN:
        data = read_world(folder, domain, row)
        samples.extend((domain, data, case) for case in examples(domain, data[0]))
    sheet([samples[i] for i in (0, 2, 4, 5)], images / "forecast.png", row.size)
    movie = (im for i, sample in enumerate(samples) for im in scene(*sample, i%2+1, row.size))
    write(videos / "forecast.mp4", movie, len(samples)*96)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--corpus", default=T.DEFAULT_CORPUS, type=Path)
    p.add_argument("--size", type=int, choices=(4, 20), help="Bank size, defaults to info.json or 20")
    render(**vars(p.parse_args()))
