"""Task 00228. Compare live and exponentially averaged corrections at 60k and 480k.

The nine clips and their timing are shared with vm-00212. Read center errors
from the same archives as the aggregate scores. Select clips before reading
forecasts and annotate the featured square after prediction.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from auto_mask_media import bold, tile
import composite_world as W
import latest_media as L
import motion_media as M
import readme_images as R
import wm_video as V


LABELS = ("Actual", "Live 60k", "Slow 60k", "Live 480k", "Slow 480k")
LIVE, SLOW = "#b54916", "#007568"
BRIGHT = (V.REAL, "#ffbc8a", "#7bded1", "#ffbc8a", "#7bded1")
TITLE = "Live and slow correction weights"


def load(out, latest):
    clips = []
    for tick in (60000, 480000):
        for folder in (latest / "Latest_s1", out / "Slow_s1"):
            movie = np.load(folder / f"movie_{tick}.npy", allow_pickle=False, mmap_mode="r")
            if movie.shape != (128, 32, 64, 64) or movie.dtype != np.uint8:
                raise ValueError(f"Incomplete forecasts for {folder} at {tick}")
            where = W.OPEN_SEEDS.index(M.RECORDING), M.PERM
            with np.load(folder / f"forecast_{tick}.npz", allow_pickle=False) as raw:
                np.testing.assert_array_equal(movie[:, np.array(M.TICKS)-1], raw["images"][where])
                clip = L.Clip(movie, *(raw[k][where] for k in ("dist", "found", "eligible", "hit")))
            np.testing.assert_array_equal(clip.hit, clip.found & clip.eligible & (clip.distance <= 2))
            if clips:
                np.testing.assert_array_equal(clip.eligible, clips[0].eligible)
            clips.append(clip)
    return clips


def sheet(exam, case, clips, path):
    im, d = M.heading(TITLE, f"Seed 1    /    Recording 1001    /    Held-out combination 3    /    "
                      f"Copy {case.copy}    /    Last input at tick {case.tick}", 1050)
    d.text((20, 82), "Yellow marks the bouncing square’s center and its tile at the end of each four-frame observation group.",
           font=V.font(15), fill=R.INK)
    for j, h in enumerate(M.ENDS):
        x = 26+156*j
        im.paste(M.observation(exam, case, h, 128), (x, 111))
        d.text((x+64, 257), f"t = {h}", font=bold(15), fill=R.INK, anchor="mm")
    d.text((20, 285), "Live learns corrections from the newest window. Slow averages the correction weights with a 7,000-update half-life.",
           fill=R.MUTED_INK, font=V.font(15))
    d.text((20, 310), "Both use the same frozen predictor and the same 24 frames. The numbers mark training ticks at each checkpoint.",
           fill=R.MUTED_INK, font=V.font(15))
    for i, (label, ink) in enumerate(zip(LABELS, (R.INK, LIVE, SLOW, LIVE, SLOW))):
        x = 84+172*i
        d.text((x+84, 359), label, font=bold(16), fill=ink, anchor="mm")
        for j, h in enumerate(M.TICKS):
            y = 378+201*j
            if i == 0:
                d.text((42, y+84), f"+{h}", font=bold(18), anchor="mm", fill=R.INK)
                frame = exam.frames[case.copy, case.tick+h]
                text, color = L.visibility(exam, case, j), R.MUTED_INK
            else:
                frame = clips[i-1].frames[case.index, h-1]
                text, color = L.result(clips[i-1], case, j, False)
            im.paste(tile(frame, 168), (x, y))
            d.text((x+84, y+182), text, font=bold(14), anchor="mm", fill=color)
    d.text((20, 991), "Each label gives the bouncing square’s center error. A hit requires the correct shade within two pixels.",
           font=V.font(15), fill=R.MUTED_INK)
    d.text((20, 1016), "A missing detection counts as a miss. A target less than half visible is excluded.",
           font=V.font(15), fill=R.MUTED_INK)
    R.fit(im, str(path.absolute()))


def scene(exam, case, clips, number, count):
    base = Image.new("RGB", (1280, 720), "#11161e")
    d = ImageDraw.Draw(base)
    d.text((24, 34), TITLE, font=bold(24), fill=V.INK, anchor="lm")
    d.text((1256, 34), f"Scene {number} of {count}    /    Copy {case.copy}    /    Last input at tick {case.tick}",
           font=V.font(18), fill=V.INK, anchor="rm")
    d.text((1256, 78), "Seed 1    /    Recording 1001    /    Held-out combination 3", font=V.font(18),
           fill=M.MUTED, anchor="rm")
    d.rectangle((24, 66, 48, 90), fill=(M.GRAY[case.law],)*3, outline=M.GOLD, width=2)
    d.text((62, 78), M.LAWS[case.law], font=bold(19), fill=M.GOLD, anchor="lm")
    observed = base.copy()
    d = ImageDraw.Draw(observed)
    d.text((24, 132), "Current frame", font=bold(19), fill=V.REAL, anchor="lm")
    d.text((304, 132), "The same 24 observations for all four forecasts", font=bold(19), fill=V.INK, anchor="lm")
    d.text((1256, 132), "Oldest first", font=V.font(17), fill=M.MUTED, anchor="rm")
    cards = (("Live", "One new window per update", "Training changes the gate and selected experts.",
              "The correction model learns without replay."),
             ("Slow", "An average of the live weights", "Each update moves the copy toward the new weights.",
              "The contribution of past weights halves every 7,000 updates."))
    for j, (name, subtitle, first, second) in enumerate(cards):
        x = 24+624*j
        d.rectangle((x, 425, x+607, 624), fill="#202a36")
        d.text((x+20, 462), name, font=bold(23), fill=BRIGHT[j+1], anchor="lm")
        d.text((x+20, 508), subtitle, font=bold(19), fill=V.INK, anchor="lm")
        d.text((x+20, 552), first, font=V.font(17), fill=M.MUTED, anchor="lm")
        d.text((x+20, 586), second, font=V.font(17), fill=M.MUTED, anchor="lm")
    d.text((24, 669), "Both use the same frozen predictor. We compare their forecasts after 60k and 480k training ticks.",
           font=V.font(18), fill=V.INK, anchor="lm")
    for n in range(24):
        h = n-23
        now = case.copy, case.tick+h
        observed.paste(L.frame_panel(exam.frames[now], exam.xy[now][case.law]), (24, 161))
        observed.paste(tile(exam.frames[now], 76), (304+79*(n%12), 189+83*(n//12)))
        im = observed.copy()
        ImageDraw.Draw(im).text((279, 78), f"Observation {n+1} of 24", font=bold(19), fill=V.REAL, anchor="lm")
        yield from [np.asarray(im)]*(5 if h in M.ENDS else 1)

    d = ImageDraw.Draw(base)
    for i, label in enumerate(LABELS):
        x = 136+252*i
        d.text((x, 126), label, font=bold(19), fill=BRIGHT[i], anchor="mm")
        d.text((x, 464), label, font=bold(17), fill=BRIGHT[i], anchor="mm")
    d.text((24, 416), "Center error for the marked square", font=bold(19), fill=V.INK, anchor="lm")
    d.text((1256, 416), "Yellow corners mark the true position. A hit requires the right shade within two pixels.",
           font=V.font(17), fill=M.MUTED, anchor="rm")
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
            d.text((233, y), L.visibility(exam, case, j), font=V.font(17), fill=M.MUTED, anchor="rm")
            for i, clip in enumerate(clips, 1):
                text, color = L.result(clip, case, j, True)
                d.text((136+252*i, y), text, font=bold(18), fill=color, anchor="mm")
        im = base.copy()
        ImageDraw.Draw(im).text((279, 78), f"Forecast +{h} of 32", font=bold(19), fill=V.DREAM, anchor="lm")
        xy = exam.xy[case.copy, case.tick+h, case.law]
        frames = (exam.frames[case.copy, case.tick+h], *(c.frames[case.index, h-1] for c in clips))
        for i, frame in enumerate(frames):
            im.paste(L.frame_panel(frame, xy), (24+252*i, 151))
        yield from [np.asarray(im)]*{8: 5, 16: 7, 32: 7}.get(h, 1)


def series(out):
    runs = json.loads((out / "summary.json").read_text())["runs"]
    rows = []
    for seed in (1, 2):
        for j, group in enumerate(L.GROUPS):
            def accuracy(record):
                return 100*record[group]["accuracy"][1]

            curves, dense = [], []
            for name in ("Latest", "Slow"):
                run = runs[f"{name}_s{seed}"]
                values = np.array([accuracy(run["by_save"][str(1000*t)]) for t in L.STEPS])
                dense.append(accuracy(run["dense"]))
                means = [accuracy(run["means"][key]) for key in ("60000", "480000")]
                np.testing.assert_allclose(means, [values[4:10].mean(), values[-6:].mean()], atol=1e-5)
                curves.append(values)
            np.testing.assert_allclose(dense[0], dense[1])
            rows.append((seed, j, dense[0], *curves))
    return rows


def curves(rows, path):
    width, height = 960, 1132
    fig = R.plt.figure(figsize=(width/100, height/100), dpi=100)

    def text(x, y, label, size=10, bold=False, color=R.INK, align="left"):
        fig.text(x/width, 1-y/height, label, fontsize=size, color=color, va="center", ha=align,
                 weight="bold" if bold else "normal")

    text(20, 25, "Do slower weight changes improve forecasts?", 16, True)
    text(20, 57, "Accuracy 16 frames ahead. A hit requires the correct shade within two pixels. The first assignment ends at 20k.",
         color=R.MUTED_INK)
    text(20, 82, "Points are one checkpoint apart. The shaded windows cover 35k–60k and 455k–480k ticks. Each contains six saves.",
         color=R.MUTED_INK)
    values = np.concatenate([np.r_[dense, live, slow] for _, _, dense, live, slow in rows])
    if not ((values >= 0) & (values <= 100)).all():
        raise ValueError("Invalid +16 accuracy")
    gap = next(n for n in (1, 2, 5, 10, 20, 25) if np.ptp(values) <= 5*n)
    levels = np.arange(np.floor(values.min()/gap), np.ceil(values.max()/gap)+1)*gap
    for seed, row, dense, live, slow in rows:
        x, y = 64+465*(seed-1), 173+209*row
        ax = fig.add_axes([x/width, 1-(y+147)/height, 400/width, 147/height])
        text(x, y-18, f"Seed {seed}    /    {L.TITLES[row]}", 11, True)
        ax.set_facecolor(R.SURFACE)
        ax.spines[:].set_visible(False)
        for k in (4, 13):
            ax.axvspan(k-.45, k+5.45, color="#e8eff4", lw=0)
        ax.axvline(1, color="#818d96", lw=1, ls=":")
        ax.axhline(dense, color=L.DENSE, lw=1.8, ls="--", label="Frozen Dense")
        ax.plot(live, ms=4.2, lw=1.6, color=LIVE, marker="s", label="Live")
        ax.plot(slow, ms=4.5, lw=1.9, color=SLOW, marker="o", label="Slow    /    7,000-update half-life")
        ax.set_xlim(-.5, len(L.STEPS)-.5)
        ax.set_ylim(levels[0]-.2*gap, levels[-1]+.2*gap)
        ax.set_yticks(levels, labels=[f"{v:.0f}%" for v in levels])
        indices = [1, 4, 9, 11, 13, 18]
        ax.set_xticks(indices, labels=[f"{L.STEPS[i]}k" for i in indices])
        ax.tick_params(length=0, pad=5, colors=R.MUTED_INK, labelsize=9)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#d9dfe4", lw=.8)
    fig.legend(*ax.get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5, 1-117/height),
               frameon=False, ncol=3, fontsize=11)

    text(20, 799, "Accuracy and variation across the final six checkpoints, 455k–480k", 13, True)
    text(20, 830, "The final columns give the standard deviation of accuracy over those six saves. Differences and SD are in percentage points.",
         color=R.MUTED_INK)
    columns = (245, 338, 432, 552, 696, 823, 908)
    text(20, 866, "Seed", bold=True)
    text(82, 866, "Group", bold=True)
    labels = ("Dense", "Live", "Slow", "Slow − Live", "Slow − Dense", "Live SD", "Slow SD")
    for x, title in zip(columns, labels):
        text(x, 866, title, bold=True, align="center")
    for seed, row, dense, live, slow in rows:
        y = 898+(seed-1)*101+row*28
        text(39, y, str(seed), align="center")
        text(82, y, ("First", "Later", "Unseen")[row])
        a, b = live[-6:], slow[-6:]
        scores = (f"{dense:.2f}%", f"{a.mean():.2f}%", f"{b.mean():.2f}%",
                  f"{b.mean()-a.mean():+.2f}", f"{b.mean()-dense:+.2f}", f"{a.std():.2f}", f"{b.std():.2f}")
        for x, label, color in zip(columns, scores, (L.DENSE, LIVE, SLOW, R.INK, R.INK, LIVE, SLOW)):
            text(x, y, label, color=color, align="center")
    text(20, 1090, "Live learns from one new window per update. Slow averages its gate and expert weights without changing Live.",
         color=R.MUTED_INK)
    text(20, 1114, "The target is at least two points over Live and over Dense in both seeds for each group.",
         color=R.MUTED_INK)
    R.save(fig, str(path.absolute()))


def render(out, latest, images):
    exam = W.exam(M.RECORDING, M.PERM)
    cases = M.examples(exam)
    clips = load(out, latest)
    curves(series(out), images / "curves.png")
    sheet(exam, cases[0], clips, images / "slow.png")
    frames = (frame for i, case in enumerate(cases, 1)
              for frame in scene(exam, case, clips, i, len(cases)))
    path = out / "videos" / "slow.mp4"
    temp = path.with_suffix(".tmp.mp4")
    count = V.write_mp4(str(temp), frames, fps=M.FPS)
    if count != len(cases)*8*M.FPS:
        raise ValueError(f"Unexpected frame count {count}")
    temp.replace(path)
    print(path, count, "frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "previous", "replay", "latest", "images"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    render(args.out, args.latest, args.images)
