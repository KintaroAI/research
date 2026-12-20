"""Task 00227. Forecast corrections learned from only the newest window.

Show the same nine held-out starts as vm-00208, selected from observed motion.
Report center errors for the marked square from the archived detector results.
"""
import argparse
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw

from auto_mask_media import bold, tile
import composite_world as W
import motion_media as M
import readme_images as R
import wm_video as V


NAMES = ("Actual", "Dense 60k", "Replay 60k", "Latest 60k", "Latest 480k")
STEPS = (10, 20, *range(25, 61, 5), 120, 240, 360, *range(455, 481, 5))
GROUPS = ("first", "later", "unseen")
TITLES = ("First assignment 0", "Later assignments 1 and 2", "Unseen assignments 3–5")
LATEST, REPLAY, DENSE = "#007d6f", "#bc4e18", "#425687"


class Clip(NamedTuple):
    frames: np.ndarray
    distance: np.ndarray
    found: np.ndarray
    eligible: np.ndarray
    hit: np.ndarray


def load(out, previous, replay):
    dense, old, new = previous / "Dense_s1", replay / "Correct_s1", out / "Latest_s1"
    with np.load(old / "movie.npz", allow_pickle=False) as raw:
        replay_movie = raw["normal"]
    entries = [(dense / "movie.npy", dense / "forecast_60000.npz", M.PERM),
               (replay_movie, old / "normal_60000.npz", M.PERM-3)]
    for tick in (60000, 480000):
        entries.append((new / f"movie_{tick}.npy", new / f"forecast_{tick}.npz", M.PERM))
    clips = []
    for source, archive, p in entries:
        movie = np.load(source, allow_pickle=False, mmap_mode="r") if isinstance(source, Path) else source
        if movie.shape != (128, 32, 64, 64) or movie.dtype != np.uint8:
            raise ValueError(f"Invalid forecasts for {archive}")
        where = W.OPEN_SEEDS.index(M.RECORDING), p
        with np.load(archive, allow_pickle=False) as raw:
            np.testing.assert_array_equal(movie[:, np.array(M.TICKS)-1], raw["images"][where])
            clip = Clip(movie, *(raw[k][where] for k in ("dist", "found", "eligible", "hit")))
        np.testing.assert_array_equal(clip.hit, clip.found & clip.eligible & (clip.distance <= 2))
        if clips:
            np.testing.assert_array_equal(clip.eligible, clips[0].eligible)
        clips.append(clip)
    return clips


def result(clip, case, j, dark):
    key = case.index, j, case.law
    if not clip.eligible[key]:
        return "Excluded", M.MUTED if dark else R.MUTED_INK
    miss = "#ffb780" if dark else "#943910"
    if not clip.found[key]:
        return "Not detected", miss
    status = "Hit" if clip.hit[key] else "Miss"
    color = ("#78e6ca" if dark else "#006351") if clip.hit[key] else miss
    return f"{status}   {clip.distance[key]:.2f} px", color


def visibility(exam, case, j):
    return f"{exam.visible[case.copy, case.tick+M.TICKS[j], case.law]:.0%} visible"


def sheet(exam, case, clips, path):
    im, d = M.heading("Forecasts with and without replay",
                      f"Seed 1    /    Recording 1001    /    Held-out combination 3    /    Copy {case.copy}    /    "
                      f"Last input at tick {case.tick}", 1050)
    d.text((20, 82), "Yellow marks the bouncing square’s center and its tile. Each image ends a group of four observations.",
           font=V.font(15), fill=R.INK)
    for j, h in enumerate(M.ENDS):
        x = 26+156*j
        im.paste(M.observation(exam, case, h, 128), (x, 111))
        d.text((x+64, 257), f"t = {h}", font=bold(15), fill=R.INK, anchor="mm")
    d.text((20, 285), "Dense stays frozen. Replay trains corrections on the newest window plus seven replay draws per step.",
           fill=R.MUTED_INK, font=V.font(15))
    d.text((20, 310), "Latest trains on the newest window alone. Counts refer to training ticks. All forecasts use the same 24 inputs.",
           fill=R.MUTED_INK, font=V.font(15))
    for i, label in enumerate(NAMES):
        x = 84+172*i
        d.text((x+84, 359), label, font=bold(16), fill=R.INK, anchor="mm")
        for j, h in enumerate(M.TICKS):
            y = 378+201*j
            if i == 0:
                d.text((42, y+84), f"+{h}", font=bold(18), anchor="mm", fill=R.INK)
                frame = exam.frames[case.copy, case.tick+h]
                text, color = visibility(exam, case, j), R.MUTED_INK
            else:
                clip = clips[i-1]
                frame = clip.frames[case.index, h-1]
                text, color = result(clip, case, j, False)
            im.paste(tile(frame, 168), (x, y))
            d.text((x+84, y+182), text, font=bold(14), anchor="mm", fill=color)
    d.text((20, 991), "Labels give the bouncing square’s center error. A hit requires the correct shade within two pixels.",
           font=V.font(15), fill=R.MUTED_INK)
    d.text((20, 1016), "A missing detection counts as a miss. A target less than half visible is excluded.",
           font=V.font(15), fill=R.MUTED_INK)
    R.fit(im, str(path.absolute()))


def frame_panel(frame, xy):
    # Draw corners at an integer pixel scale before fitting five panels side by side.
    panel = tile(frame, 256)
    M.corners(panel, [xy])
    return panel.resize((224, 224), Image.Resampling.NEAREST)


def scene(exam, case, clips, number, count):
    base = Image.new("RGB", (1280, 720), "#11161e")
    d = ImageDraw.Draw(base)
    d.text((24, 34), "Forecasts with and without replay", font=bold(24), fill=V.INK, anchor="lm")
    d.text((1256, 34), f"Scene {number} of {count}    /    Copy {case.copy}    /    Final input at tick {case.tick}",
           font=V.font(18), fill=V.INK, anchor="rm")
    d.text((1256, 78), "Seed 1    /    Recording 1001    /    Held-out combination 3", font=V.font(18),
           fill=M.MUTED, anchor="rm")
    d.rectangle((24, 66, 48, 90), fill=(M.GRAY[case.law],)*3, outline=M.GOLD, width=2)
    d.text((62, 78), M.LAWS[case.law], font=bold(19), fill=M.GOLD, anchor="lm")
    for i, label in enumerate(NAMES):
        d.text((24+252*i, 126), label, font=bold(19), fill=V.INK if i else V.REAL, anchor="lm")
    observed = base.copy()
    d = ImageDraw.Draw(observed)
    descriptions = (("Frozen predictor", "No corrections"), ("With replay", "8 windows per step"),
                    ("Newest only", "1 window per step"), ("Newest only", "1 window per step"))
    for j, (title, note) in enumerate(descriptions, 1):
        x = 24+252*j
        d.rectangle((x, 151, x+223, 374), fill="#202a36")
        d.text((x+112, 228), title, font=bold(18), fill=V.INK, anchor="mm")
        d.line((x+28, 260, x+196, 260), width=2, fill="#617182")
        d.text((x+112, 292), note, font=V.font(17), fill=M.MUTED, anchor="mm")
    d.text((24, 425), "All four forecasts use these 24 frames.", font=bold(19), fill=V.INK, anchor="lm")
    d.text((1256, 425), "The correction models share the same frozen Dense predictor.",
           font=V.font(17), fill=M.MUTED, anchor="rm")
    for n in range(24):
        h = n-23
        now = case.copy, case.tick+h
        observed.paste(frame_panel(exam.frames[now], exam.xy[now][case.law]), (24, 151))
        observed.paste(tile(exam.frames[now], 96), (42+100*(n%12), 468+100*(n//12)))
        im = observed.copy()
        ImageDraw.Draw(im).text((279, 78), f"Observation {n+1} of 24", font=bold(19), fill=V.REAL, anchor="lm")
        yield from [np.asarray(im)]*(5 if h in M.ENDS else 1)
    d = ImageDraw.Draw(base)
    d.text((24, 416), "Center error for the marked square", font=bold(19), fill=V.INK, anchor="lm")
    d.text((1256, 416), "Yellow corners mark its true location. A hit requires the right shade within two pixels.",
           font=V.font(17), fill=M.MUTED, anchor="rm")
    for i, label in enumerate(NAMES):
        x = 24+252*i
        d.text((x+112, 464), label, font=bold(17), fill=V.REAL if not i else V.INK, anchor="mm")
    for j, h in enumerate(M.TICKS):
        y = 492+60*j
        for i in range(5):
            x = 24+252*i
            d.rectangle((x, y, x+223, y+50), fill="#202a36")
        d.text((36, y+25), f"+{h}", font=bold(17), fill=V.INK, anchor="lm")
    d.text((24, 690), "Missing detections count as misses. Targets less than half visible are excluded.",
           font=V.font(16), fill=M.MUTED, anchor="lm")
    for h in range(1, 33):
        if h in M.TICKS:
            j = M.TICKS.index(h)
            y = 517+60*j
            d.text((233, y), visibility(exam, case, j), font=V.font(17), fill=M.MUTED, anchor="rm")
            for i, clip in enumerate(clips, 1):
                text, color = result(clip, case, j, True)
                d.text((136+252*i, y), text, font=bold(18), fill=color, anchor="mm")
        im = base.copy()
        ImageDraw.Draw(im).text((279, 78), f"Forecast +{h} of 32", font=bold(19), fill=V.DREAM, anchor="lm")
        xy = exam.xy[case.copy, case.tick+h, case.law]
        frames = (exam.frames[case.copy, case.tick+h], *(c.frames[case.index, h-1] for c in clips))
        for i, frame in enumerate(frames):
            im.paste(frame_panel(frame, xy), (24+252*i, 151))
        yield from [np.asarray(im)]*{8: 5, 16: 7, 32: 7}.get(h, 1)


def curves(out, path):
    runs = json.loads((out / "summary.json").read_text())["runs"]
    width, height = 960, 1132
    fig = R.plt.figure(figsize=(width/100, height/100), dpi=100)

    def text(x, y, label, size=10, bold=False, color=R.INK, align="left"):
        fig.text(x/width, 1-y/height, label, fontsize=size, color=color, va="center", ha=align,
                 weight="bold" if bold else "normal")

    text(20, 25, "Can corrections retain the first assignment without replay?", 16, True)
    text(20, 57, "Accuracy 16 frames ahead. Each hit needs the correct shade within two pixels. After 20k, only 1 and 2 appear live.",
         color=R.MUTED_INK)
    text(20, 82, "Each step on the horizontal axis is one checkpoint. Shading marks the six saves in each comparison window.",
         color=R.MUTED_INK)
    rows = []
    for seed in (1, 2):
        data = runs[f"Latest_s{seed}"]
        for row, (group, title) in enumerate(zip(GROUPS, TITLES)):
            def accuracy(record):
                return 100*record[group]["accuracy"][1]

            latest = np.array([accuracy(data["by_save"][str(1000*t)]) for t in STEPS])
            replay = data["replay"]["by_save"]
            old = np.array([accuracy(replay[str(t*1000)]) for t in STEPS[4:10]])
            switch = accuracy(replay["20000"]) if group != "unseen" else None
            dense = accuracy(data["dense"])
            means = (accuracy(data["replay"]["mean"]), accuracy(data["means"]["60000"]),
                     accuracy(data["means"]["480000"]))
            np.testing.assert_allclose(means, (old.mean(), latest[4:10].mean(), latest[-6:].mean()), atol=1e-5)
            rows.append((seed, row, latest, old, switch, dense, means))
    values = np.concatenate([np.r_[latest, old, dense, dense if switch is None else switch]
                             for seed, row, latest, old, switch, dense, means in rows])
    if not ((values >= 0) & (values <= 100)).all():
        raise ValueError("Invalid +16 accuracy")
    step = next(n for n in (1, 2, 5, 10, 20, 25) if np.ptp(values) <= 5*n)
    levels = np.arange(np.floor(values.min()/step), np.ceil(values.max()/step)+1)*step
    for seed, row, latest, old, switch, dense, means in rows:
        x, y = 64+465*(seed-1), 173+209*row
        ax = fig.add_axes([x/width, 1-(y+147)/height, 400/width, 147/height])
        text(x, y-18, f"Seed {seed}    /    {TITLES[row]}", 11, True)
        ax.set_facecolor(R.SURFACE)
        ax.spines[:].set_visible(False)
        for k in (4, 13):
            ax.axvspan(k-.45, k+5.45, color="#e8eff4", lw=0)
        ax.axvline(1, color="#818d96", lw=1, ls=":")
        ax.axhline(dense, color=DENSE, lw=1.8, ls="--", label="Frozen Dense")
        ax.plot(np.arange(4, 10), old, ms=5, lw=1.8, color=REPLAY, marker="s", label="Replay")
        if switch is not None:
            ax.plot([1], [switch], ms=5, color=REPLAY, marker="s")
        ax.plot(np.arange(len(STEPS)), latest, ms=4.5, lw=1.8, color=LATEST, marker="o", label="Latest")
        ax.set_xlim(-.5, 18.5)
        ax.set_ylim(levels[0]-.2*step, levels[-1]+.2*step)
        ax.set_yticks(levels, labels=[f"{v:.0f}%" for v in levels])
        indices = [1, 4, 9, 11, 13, 18]
        ax.set_xticks(indices, labels=[f"{STEPS[i]}k" for i in indices])
        ax.tick_params(length=0, pad=5, colors=R.MUTED_INK, labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d9dfe4", lw=.8)
    fig.legend(*ax.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5, 1-117/height),
               frameon=False, ncol=3, fontsize=11)
    text(20, 799, "Mean accuracy across the shaded checkpoints", 13, True)
    text(20, 830, "Replay covers 35k–60k. Both differences compare Latest with that same Replay mean, in percentage points.",
         color=R.MUTED_INK)
    columns = (296, 400, 527, 702, 872)
    text(20, 866, "Seed", bold=True)
    text(88, 866, "Assignments", bold=True)
    for x, title in zip(columns, ("Dense", "Replay", "Latest 35–60k", "Latest 455–480k", "Differences")):
        text(x, 866, title, bold=True, align="center")
    for seed, row, latest, old, switch, dense, (ref, early, late) in rows:
        y = 898+(seed-1)*101+row*28
        text(39, y, str(seed), align="center")
        text(88, y, ("First", "Later", "Unseen")[row])
        for x, val, color in zip(columns, (dense, ref, early, late), (DENSE, REPLAY, LATEST, LATEST)):
            text(x, y, f"{val:.2f}%", color=color, align="center")
        text(columns[-1], y, f"{early-ref:+.2f} / {late-ref:+.2f}", align="center")
    text(20, 1090, "Dense had already seen all three training assignments. Latest uses one newest window per update.",
         color=R.MUTED_INK)
    text(20, 1114, "Latest at 480k matches Replay’s number of window presentations, with more update steps and new footage.",
         color=R.MUTED_INK)
    R.save(fig, str(path.absolute()))


def render(out, previous, replay, images):
    exam = W.exam(M.RECORDING, M.PERM)
    cases = M.examples(exam)
    clips = load(out, previous, replay)
    curves(out, images / "curves.png")
    sheet(exam, cases[0], clips, images / "latest.png")
    frames = (frame for i, case in enumerate(cases, 1)
              for frame in scene(exam, case, clips, i, len(cases)))
    path = out / "videos" / "latest.mp4"
    temp = path.with_suffix(".tmp.mp4")
    count = V.write_mp4(str(temp), frames, fps=M.FPS)
    if count != len(cases)*8*M.FPS:
        raise ValueError(f"Unexpected frame count {count}")
    temp.replace(path)
    print(path, count, "frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "previous", "replay", "images"):
        parser.add_argument("--"+arg, type=Path, required=True)
    render(**vars(parser.parse_args()))
