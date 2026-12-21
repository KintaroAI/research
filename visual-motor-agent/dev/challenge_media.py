"""Task 00233. Replay the first and last contests and compare the frozen teams.

The colored trio is the one in effect at the displayed tick. A challenger
enters only on the tick after the old team has learned and the verdict is in.
"""
import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw

from auto_mask_media import tile
from composite_score import score
import composite_world as W
import latest_media as L
import latest_model as V
import motion_media as M
import readme_images as R
from slow_switch import BG, INK, DIM, CARD, GOLD, label
from twenty_figure import tint
from twenty_media import PANEL, marked, write


ARMS = ("Warm", "WarmRandom", "Cold", "ColdRandom")
NAMES = ("Actual", "Warm", "Warm random", "Cold", "Cold random")
COLUMNS = (427, 1052)
ROLES = ("Leader", "Second", "High error", "Challenger")
COLORS = ("#54e5bd", "#a2beff", "#ffac74", "#eb99ea")
POLICY, RANDOM, DENSE = "#006b6a", "#bf531d", "#536587"
MOVIES = (0, 10000, 60000, 420000)


class Episode(NamedTuple):
    active: np.ndarray      # 500 x 3, the team at each tick before any verdict
    pending: np.ndarray     # challenger from issue through verdict, -1 otherwise
    verdict: np.ndarray     # tick of each verdict within the episode
    winner: np.ndarray      # lowest error among incumbents before replacement
    out: np.ndarray         # departing ID, -1 for no change
    after: np.ndarray       # newly ranked trio


def episodes(folder, end):
    """Reconcile training and verdict logs before exposing either to the renderer."""
    with np.load(folder / f"training_{end}.npz") as f:
        starts, teams = f["starts"], f["ids"]
    with np.load(folder / f"contests_{end}.npz") as f:
        origin, ids, errors, after, swap = (f[k] for k in ("origin", "ids", "errors", "after", "swap"))
    base = 500*np.arange(end//500)[:, None]
    np.testing.assert_array_equal(starts, (base+np.arange(469)).ravel())
    np.testing.assert_array_equal(origin, (base+np.arange(23, 488, 16)).ravel()[1:])
    if (teams.shape != (len(starts), 3) or ids.shape != (len(origin), 4) or ids.shape != errors.shape
            or (ids < 0).any() or (ids >= 20).any() or (np.diff(np.sort(ids, axis=1), axis=1) == 0).any()
            or not np.isfinite(errors).all() or (errors < 0).any() or not np.isin(swap, [-1, 0, 2]).all()):
        raise ValueError("Invalid challenger contest")
    # For start s the update happens at s+31 and the verdict at origin+8.
    # The first update affected by this verdict therefore has s > origin-23.
    current = np.searchsorted(origin-23, starts, side="left")
    np.testing.assert_array_equal(teams, np.vstack((teams[0], after))[current])
    ranked = np.lexsort((ids[:, :3], errors[:, :3]), axis=1)
    leaders = np.take_along_axis(ids[:, :3], ranked, axis=1)
    np.testing.assert_array_equal(teams[np.searchsorted(starts, origin-23)], ids[:, :3])
    best, _, worst = np.take_along_axis(errors[:, :3], ranked, axis=1).T
    np.testing.assert_array_equal(swap, np.where(errors[:, 3] < best, 0, np.where(errors[:, 3] > worst, 2, -1)))
    out = np.where(swap < 0, -1, leaders[np.arange(len(origin)), swap].astype(int))
    changed = np.where(leaders == out[:, None], ids[:, 3:4], leaders)
    np.testing.assert_array_equal(np.sort(changed), np.sort(after))
    views = []
    for begin in (0, end-500):
        part = (origin >= begin) & (origin < begin+500)
        issued = origin[part]-begin
        pending = np.full(500, -1, int)
        pending[issued[:, None]+np.arange(9)] = ids[part, 3:4]
        active = np.full((500, 3), -1, int)
        active[31:] = teams[(starts >= begin) & (starts < begin+500)]
        if begin:
            active[:31] = active[31]
        views.append(Episode(active, pending, issued+8, leaders[part, 0], out[part], after[part]))
    return views


def lamp(d, x, i, color=None):
    left, top = x+62*(int(i)%5), 163+62*(int(i)//5)
    d.rounded_rectangle((left, top, left+54, top+54), 6, fill=color or CARD)
    label(d, left+27, top+27, str(i), 23, BG if color else DIM, True, "mm")


def status(d, x, row, t):
    """Show only information available by t, with the most recent completed contest below."""
    j = row.verdict.searchsorted(t, side="right")
    swaps = np.count_nonzero(row.out[:j] >= 0)
    if row.pending[t] != -1:
        wait = int(row.verdict.searchsorted(t))
        remaining = row.verdict[wait]-t
        msg = f"Verdict in {remaining} ticks" if remaining else "Verdict after this update"
        if remaining == 1:
            msg = "Verdict next tick"
    elif t < 31:
        msg = "Collecting observations" if t < 23 else "All 20 predict for calibration"
    else:
        msg = "Three predictors learn"
    label(d, x, 447, msg, 18, INK, True)
    label(d, x+499, 447, f"Swaps  {swaps}   /   Trials  {j}", 17, DIM, anchor="rm")
    if j == 0:
        text = "First ranking at tick 31" if row.active[0, 0] < 0 else "Previous trio carried over"
        label(d, x+15, 515, text if t < 31 else "Initial trio selected", 18, DIM)
        return
    i = j-1
    verdict, leaving = row.verdict[i], row.out[i]
    challenger = row.pending[verdict]
    outcome = f"ID {challenger} stays out" if leaving < 0 else f"ID {challenger} replaces {leaving}"
    label(d, x+15, 493, f"Latest trial    /    ID {row.winner[i]} led the original three", 17, DIM)
    label(d, x+15, 536, outcome, 19, GOLD if leaving >= 0 else INK, True)
    label(d, x+483, 536, "Trio    " + " · ".join(map(str, row.after[i])), 17, INK, True, "rm")


def replay(frames, views, begin, end):
    """One real episode at a time. Keep the timeline empty until its choices occur."""
    im = Image.new("RGB", (1600, 960), BG)
    d = ImageDraw.Draw(im)
    label(d, 30, 40, "Which Transformers keep their place?", 31, INK, True)
    chapter = "Opening episode" if begin == 0 else "Final episode"
    label(d, 30, 82, f"{chapter}    /    Seed 1    /    {end//1000}k training ticks    /    Assignment {1+(begin//500)%2}",
          19, DIM)
    d.line((30, 108, 1560, 108), fill=CARD, width=2)
    label(d, 30, 135, "Real training frame", 21, INK, True)
    lines = ("Every 16 ticks one outsider", "predicts alongside the trio.",
             "Eight ticks later we compare", "the errors on real frames.", "",
             "Beat the best and take its", "place. Do worse than the", "worst and take its place.", "Otherwise stay out.", "", "The original three learn first.", "The new ranking takes effect", "on the following tick.")
    for j, text in enumerate(lines):
        label(d, 30, 570+27*j, text, 18, GOLD if j >= 10 else DIM)
    for x, arm, desc in zip(COLUMNS, ("Warm", "Cold"), ("60k Clock history", "Fresh weights")):
        label(d, x, 135, arm, 23, INK, True)
        label(d, x+499, 135, desc, 18, DIM, anchor="rm")
        for i in range(20):
            lamp(d, x, i)
            y = 625+14*i
            label(d, x-11, y+6, str(i), 14, DIM, anchor="rm")
            d.rectangle((x, y, x+499, y+12), fill=PANEL if i%2 else CARD)
        for i in range(4):
            label(d, x+318, 191+62*i, ROLES[i], 17, COLORS[i], True)
        d.rounded_rectangle((x, 469, x+499, 563), 7, fill=PANEL)
        label(d, x, 594, "Roles by ID over this episode", 18, INK, True)
        for pos in (0, 125, 250, 375, 499):
            d.line((x+pos, 622, x+pos, 906), fill="#576779")
            label(d, x+pos, 929, str(pos), 15, DIM, anchor="mm")
    for t, frame in enumerate(frames):
        groups = [(*row.active[t], row.pending[t]) for row in views]
        for x, roles in zip(COLUMNS, groups):
            for i, color in zip(roles, COLORS):
                if i >= 0:
                    y = 625+14*int(i)
                    d.line((x+t, y, x+t, y+12), fill=color)
        now = im.copy()
        pen = ImageDraw.Draw(now)
        now.paste(tile(frame, 320), (30, 163))
        label(pen, 1560, 40, f"Tick {begin+t:,}", 27, GOLD, True, "rm")
        label(pen, 1560, 82, f"Episode {begin//500+1} of {end//500}    /    Local tick {t} of 499", 18, DIM, anchor="rm")
        text = "Update window filling" if t < 31 else f"Learning step {t-30} of 469"
        label(pen, 30, 518, text, 20, GOLD, True)
        for x, roles, row in zip(COLUMNS, groups, views):
            pen.line((x+t+1, 622, x+t+1, 906), fill=GOLD, width=2)
            for j, (i, color) in enumerate(zip(roles, COLORS)):
                if i >= 0:
                    lamp(pen, x, i, color)
                label(pen, x+499, 191+62*j, str(i) if i >= 0 else "—", 21, color, True, "rm")
            status(pen, x, row, t)
        yield np.asarray(now)


def activity(runs, end, path):
    """Share of actual updates and separate pre-replacement wins in aligned 5k bins."""
    n = end//5000
    im, d = M.heading("Who stays active and who wins?",
                      "Each column spans 5,000 ticks. A win goes to the best of the three before the swap.", 1464)
    for i, value in enumerate((0, .1, .25, .5, .75, 1)):
        x = 20+94*i
        d.rectangle((x, 82, x+20, 99), fill=tint(value), outline=R.GRID)
        label(d, x+30, 91, f"{value:.0%}", 14, R.INK)
    label(d, 938, 91, "Rows show Transformer IDs", 14, R.MUTED_INK, anchor="rm")
    for row, arm in enumerate(("Warm", "Cold")):
        for col, seed in enumerate((1, 2)):
            x = 44+470*col
            top = 136+663*row
            label(d, x-24, top, f"{arm}    /    Seed {seed}", 19, R.INK, True)
            bins = runs[f"{arm}_s{seed}"]["activity"]["bins"]
            np.testing.assert_array_equal([b["start"] for b in bins], np.arange(n)*5000)
            for j, (key, title) in enumerate((("active_share", "Share of updates"), ("win_share", "Share of wins"))):
                y = top+65+310*j
                a = np.asarray([b[key] for b in bins])
                if a.shape != (n, 20) or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
                    raise ValueError("Bad activity shares")
                np.testing.assert_allclose(a.sum(1), 3 if j == 0 else 1)
                label(d, x, y-25, title, 15, POLICY, True)
                final = a[-1].argmax()
                label(d, x+420, y-25, f"Final bin peak    ID {final}    {a[-1, final]:.1%}",
                      14, R.MUTED_INK, anchor="rm")
                for i, values in enumerate(a.T):
                    yy = y+12*i
                    label(d, x-6, yy+5, str(i), 11, R.MUTED_INK, anchor="rm")
                    for k, v in enumerate(values):
                        left = x+420*k//n
                        d.rectangle((left, yy, x+420*(k+1)//n-1, yy+10), fill=tint(v))
                for t in (range(0, 61, 10) if end == 60000 else range(0, 421, 60)):
                    xx = x+420*t*1000//end
                    label(d, xx, y+254, f"{t}k", 12, R.MUTED_INK, anchor="mm")
    R.fit(im, str(path.absolute()))


def learning(summary, end, path):
    ticks = summary["saves"]
    if ticks[0] != 0 or ticks[-1] != end:
        raise ValueError("Missing initial or final forecast")
    runs = summary["runs"]
    im, d = M.heading("Do error-based swaps improve the forecast?",
                      "Unseen combinations    /    Individual squares correct at +16    /    Percent of eligible targets", 934)
    for i, (text, color) in enumerate((("Error-based swaps", POLICY), ("Random swaps", RANDOM), ("Frozen Dense", DENSE))):
        left = 20+220*i
        d.line((left, 94, left+24, 94), fill=color, width=3)
        label(d, left+32, 94, text, 15, color, True)
    label(d, 940, 94, "One point per save", 14, R.MUTED_INK, anchor="rm")
    for row, arm in enumerate(("Warm", "Cold")):
        series = []
        for seed in (1, 2):
            dense = runs[f"Dense_s{seed}"]["mean"]["unseen"]["accuracy"][1]
            pair = []
            for name in (arm, arm+"Random"):
                scores = runs[f"{name}_s{seed}"]["by_save"]
                pair.append([scores[str(t)]["unseen"]["accuracy"][1] for t in ticks])
            series.append(np.array([*pair, [dense]*len(ticks)])*100)
        low = max(0, 5*np.floor((np.min(series)-1)/5))
        high = 5*np.ceil((np.max(series)+1)/5)
        for col, lines in enumerate(series):
            x, y = 58+470*col, 205+362*row
            label(d, x-38, y-62, f"{arm}    /    Seed {col+1}", 19, R.INK, True)
            label(d, x-38, y-29, f"At {end//1000}k", 14, R.MUTED_INK)
            for j, (text, color) in enumerate(zip(("Team", "Random", "Dense"), (POLICY, RANDOM, DENSE))):
                label(d, x+44+120*j, y-29, f"{text} {lines[j,-1]:.2f}", 14, color, True)

            def height(v):
                return round(y+224*(high-v)/(high-low))

            xs = np.rint(np.linspace(x, x+394, len(ticks))).astype(int)
            for value in np.arange(low, high+1, 5):
                h = height(value)
                label(d, x-8, h, f"{value:.0f}%", 13, R.MUTED_INK, anchor="rm")
                d.line((x, h, x+394, h), fill=R.GRID)
            for xx, tick in zip(xs, ticks):
                if tick in (0, 10000, 35000, 60000, 240000, 395000, 420000):
                    label(d, xx, y+244, f"{tick//1000}k", 13, R.MUTED_INK, anchor="mm")
            h = height(lines[2, 0])
            for xx in range(x, x+394, 10):
                d.line((xx, h, xx+5, h), fill=DENSE, width=2)
            for idx, color in ((1, RANDOM), (0, POLICY)):
                points = [(int(xx), height(value)) for xx, value in zip(xs, lines[idx])]
                d.line(points, fill=color, width=3, joint="curve")
                for xx, yy in points:
                    d.ellipse((xx-4, yy-4, xx+4, yy+4), fill=color, outline=R.SURFACE)
    label(d, 20, 866, "The time axis gives each checkpoint equal space. Warm and Cold use separate vertical scales.", 15, R.INK)
    label(d, 20, 900, "Random controls swap at the same times. Tick zero follows calibration and precedes the first update.", 15, R.INK)
    R.fit(im, str(path.absolute()))


def forecasts(out, runs, exam, tick):
    """Reconcile the selected teams with the evaluator and check the three visible score labels."""
    where = W.OPEN_SEEDS.index(M.RECORDING), M.PERM
    clips, teams = [], []
    for arm in ARMS:
        key = f"{arm}_s1"
        folder = out / key
        meta = json.loads((folder / f"verify_{60000 if tick <= 60000 else 420000}.json").read_text())
        ids = meta["active"][str(tick)]
        if (len(ids) != 3 or len(set(ids)) != 3 or min(ids) < 0 or max(ids) > 19
                or ids != runs[key]["teams"][str(tick)]):
            raise ValueError(f"Recheck the active trio for {key} at {tick}")
        teams.append(" · ".join(map(str, ids)))
        movie = np.load(folder / f"movie_{tick}.npy", mmap_mode="r")
        if movie.shape != (128, 32, 64, 64) or movie.dtype != np.uint8:
            raise ValueError("Incomplete forecast movie")
        images = movie[:, np.array(M.TICKS)-1]
        scores = score(images, exam, M.PERM)
        fields = ("dist", "found", "eligible", "hit")
        with np.load(folder / f"forecast_{tick}.npz") as record:
            np.testing.assert_array_equal(images, record["images"][where], strict=True)
            for k in fields:
                np.testing.assert_array_equal(scores[k], record[k][where], strict=True)
        clips.append(L.Clip(movie, *(scores[k] for k in fields)))
    return clips, teams


def sheet(exam, case, saves, path):
    im, d = M.heading("How does the same forecast change with training?",
                      "Seed 1    /    Recording 1001    /    Held-out combination 3    /    "
                      f"Copy {case.copy}    /    Last input at tick {case.tick}", 394+221*len(saves))
    label(d, 20, 96, "Six snapshots from the 24 inputs. Yellow corners mark the true position of the bouncing square.",
          15, R.INK)
    for j, offset in enumerate(M.ENDS):
        x = 26+156*j
        now = case.copy, case.tick+offset
        im.paste(marked(exam.frames[now], exam.xy[now][case.law], 128), (x, 116))
        label(d, x+64, 262, f"t = {offset}", 15, R.INK, True, "mm")
    for j, name in enumerate(NAMES):
        label(d, 168+174*j, 304, name, 16, R.INK, True, "mm")
    now = case.copy, case.tick+16
    for row, (tick, (clips, teams)) in enumerate(saves.items()):
        y = 323+221*row
        label(d, 41, y+68, f"{tick//1000}k", 17, R.INK, True, "mm")
        label(d, 41, y+99, "+16", 15, R.MUTED_INK, anchor="mm")
        for j in range(5):
            x = 88+174*j
            if j == 0:
                frame = exam.frames[now]
                text, color = L.visibility(exam, case, 1), R.MUTED_INK
            else:
                clip = clips[j-1]
                frame = clip.frames[case.index, 15]
                text, color = L.result(clip, case, 1, False)
            im.paste(L.frame_panel(frame, exam.xy[now][case.law]).resize((160, 160), Image.Resampling.NEAREST), (x, y))
            label(d, x+80, y+177, text, 14, color, True, "mm")
            label(d, x+80, y+199, teams[j-1] if j else "Team IDs", 14, R.MUTED_INK, anchor="mm")
    y = 329+221*len(saves)
    label(d, 20, y, "All teams predict 16 frames ahead. Each label gives the center error in pixels for the marked square.", 15, R.INK)
    label(d, 20, y+31, "At 0k the initial trio has been selected. Warm has prior Clock training. Cold starts with fresh weights.", 15, R.INK)
    R.fit(im, str(path.absolute()))


def scene(exam, case, clips, teams, number, tick):
    base = Image.new("RGB", (1280, 720), BG)
    d = ImageDraw.Draw(base)
    label(d, 24, 34, "How well does the selected trio predict?", 25, INK, True)
    time = f"{tick:,} ticks" if tick else "Before the first update"
    label(d, 1256, 34, f"{time}    /    Crossing {number} of 3", 21, GOLD, True, "rm")
    d.rectangle((24, 66, 48, 90), fill=(M.GRAY[case.law],)*3, outline=M.GOLD, width=2)
    label(d, 62, 78, M.LAWS[case.law], 18, GOLD, True)
    label(d, 1256, 78, f"Seed 1  /  Recording 1001  /  Combination 3  /  Copy {case.copy}  /  Last input {case.tick}",
          17, DIM, anchor="rm")
    for i, name in enumerate(NAMES):
        x = 24+252*i
        label(d, x+112, 125, name, 20, INK, True, "mm")
        label(d, x+112, 397, teams[i-1] if i else "Selected IDs", 18, GOLD if i else DIM, True, "mm")
    observed = base.copy()
    d = ImageDraw.Draw(observed)
    for i in range(1, 5):
        x = 24+252*i
        d.rounded_rectangle((x, 151, x+223, 374), 7, fill=PANEL)
        label(d, x+112, 226, "60k Clock history" if i <= 2 else "Fresh predictors", 18, INK, True, "mm")
        d.line((x+28, 260, x+196, 260), width=2, fill=CARD)
        label(d, x+112, 294, "Error-based swaps" if i%2 else "Random swaps", 17, DIM, anchor="mm")
    label(d, 24, 437, "All teams see the same 24 frames.", 18, INK, True)
    label(d, 1256, 437, "At each save we freeze the trio and give its members equal weight.", 17, DIM, anchor="rm")
    for n in range(24):
        h = n-23
        now = case.copy, case.tick+h
        frame = exam.frames[now]
        observed.paste(L.frame_panel(frame, exam.xy[now][case.law]), (24, 151))
        observed.paste(tile(frame, 96), (42+100*(n%12), 466+100*(n//12)))
        im = observed.copy()
        label(ImageDraw.Draw(im), 265, 78, f"Observation {n+1} of 24", 18, INK, True)
        yield from [np.asarray(im)]*(5 if h in M.ENDS else 1)
    d = ImageDraw.Draw(base)
    label(d, 24, 445, "Center error in pixels", 18, INK, True)
    label(d, 1256, 445, "The trio uses its own predictions for the next eight-frame block.", 17, DIM, anchor="rm")
    for i in range(5):
        for j in range(3):
            x, y = 24+252*i, 477+55*j
            d.rounded_rectangle((x, y, x+223, y+49), 5, fill=PANEL)
    label(d, 24, 664, "Yellow corners mark the true location. A hit requires the correct shade within two pixels.", 17, DIM)
    label(d, 24, 694, "Missing detections count as misses. Targets less than half visible are excluded.", 17, DIM)
    for h in range(1, 33):
        if h in M.TICKS:
            j = M.TICKS.index(h)
            y = 502+55*j
            label(d, 38, y, f"+{h}", 18, INK, True)
            label(d, 232, y, L.visibility(exam, case, j), 17, DIM, anchor="rm")
            for i, clip in enumerate(clips, 1):
                text, color = L.result(clip, case, j, True)
                label(d, 136+252*i, y, text, 18, color, True, "mm")
        im = base.copy()
        label(ImageDraw.Draw(im), 265, 78, f"Forecast +{h} of 32", 18, INK, True)
        now = case.copy, case.tick+h
        frames = (exam.frames[now], *(clip.frames[case.index, h-1] for clip in clips))
        for i, frame in enumerate(frames):
            im.paste(L.frame_panel(frame, exam.xy[now][case.law]), (24+252*i, 151))
        yield from [np.asarray(im)]*{8: 5, 16: 7, 32: 7}.get(h, 1)


def render(out, images, end):
    summary = json.loads((out / f"summary_{end}.json").read_text())
    runs = summary["runs"]
    activity(runs, end, images / f"activity_{end}.png")
    learning(summary, end, images / f"learning_{end}.png")
    views = [episodes(out / f"{arm}_s1", end) for arm in ("Warm", "Cold")]
    videos = out / "videos"
    videos.mkdir(exist_ok=True)
    frames = (frame for j, start in enumerate((0, end-500))
              for frame in replay(V.episode(1, 120+start//500), [v[j] for v in views], start, end))
    write(videos / f"activity_{end}.mp4", frames, 1000)
    exam = W.exam(M.RECORDING, M.PERM)
    cases = M.examples(exam)[:3]
    if [c.law for c in cases] != [0, 1, 2]:
        raise ValueError("Expected one preselected crossing per motion law")
    saves = {t: forecasts(out, runs, exam, t) for t in MOVIES if t <= end}
    sheet(exam, cases[0], saves, images / f"forecast_{end}.png")
    frames = (frame for tick, (clips, teams) in saves.items()
              for j, case in enumerate(cases, 1)
              for frame in scene(exam, case, clips, teams, j, tick))
    write(videos / f"forecast_{end}.mp4", frames, len(cases)*len(saves)*8*M.FPS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "images"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--end", type=int, choices=(60000, 420000), required=True)
    render(**vars(parser.parse_args()))
