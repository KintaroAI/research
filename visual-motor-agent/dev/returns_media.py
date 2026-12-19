"""Task 00210. Chart retention and replay the first four starts from each world.

Run after returns_eval --summary. Use the CPU scoring thread count for the
movie. With --charts-only the only input is worlds.npz.
"""
import argparse
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import cadence_media as C
from clip_media import BOLD
from forecast_media import COLORS
import readme_images as R
import returns_eval as A
from returns_plan import BLOCKS, EARLY, LATE, cycles, views
import wm_video as V
import worlds_eval as E


# One column per checkpoint pair. Keep the same examples across all columns.
MOVIE = (("Return", "Live", EARLY[-1]), ("Return", "Live", LATE[-1]),
         ("Return", "H7000", EARLY[-1]), ("Return", "H7000", LATE[-1]),
         ("B100", "Live", EARLY[-1]), ("Feedback", "Live", EARLY[-1]))
N_EXAMPLES = 4


def series(data):
    """Equal recording weights. Keep each seed, cycle and last world distinct."""
    np.testing.assert_array_equal(data["ticks"], A.TICKS)
    scores = {}
    for arm in BLOCKS:
        np.testing.assert_array_equal(data[f"cycles_{arm}"], cycles(arm))
        shape = len(E.EXAMS), 2, len(cycles(arm)), len(A.TICKS)
        for view in views(arm):
            for last in C.WORLDS:
                for domain in C.WORLDS:
                    key = f"{arm}_{view}_{last}_{domain}_{E.KINDS[domain][0]}"
                    values = data[key]
                    if values.shape != shape or not ((values >= 0) & (values <= 1)).all():
                        raise ValueError(f"Invalid position scores for {key}")
                    scores[arm, view, last, domain] = values[..., A.TICKS.index(C.PRIMARY)].mean(0)
    return scores


def trajectory(scores, path):
    """Plot at the actual cycle times, including the two middle pairs of saves."""
    fig, axes = R.plt.subplots(2, 2, figsize=(9.6, 6.3), dpi=100)
    fig.subplots_adjust(top=.783, left=.078, bottom=.16, right=.97, wspace=.205, hspace=.39)
    fig.text(.025, .94, "Retention over a million training ticks", fontsize=16, weight="bold", color=R.INK)
    fig.text(.025, .89, "Within two pixels at +16    /    Mean of four recordings    /    Switch every 2,000 ticks",
             fontsize=10.5, color=R.MUTED_INK)
    steps = np.array(cycles("Return")) // 1000
    for col, (last, d, title) in enumerate((("discs", "court", "Ball after Discs"),
                                            ("court", "discs", "Food after Breakout"))):
        curves = {v: scores["Return", v, last, d] for v in ("Live", "H1000", "H3000", "H7000")}
        ymax = max(a.max() for a in curves.values())
        interval = next(h for h in (.05, .10, .15, .20) if ymax <= 5*h)
        levels = np.arange(6)*interval
        for row in range(2):
            ax = axes[row, col]
            ax.set_facecolor(R.SURFACE)
            ax.set_title(f"{title}    /    Seed {row+1}", loc="left", weight="bold", fontsize=11, color=R.INK)
            for i, (label, readings) in enumerate(curves.items()):
                ax.plot(steps, readings[row], label=label, color=COLORS[i], marker="os^D"[i], ms=5,
                        lw=1.85, ls=("-", "--", "-.", ":")[i])
            ax.set_xticks(steps[[0, 2, 3, 4, 5, 7]], ["160", "240", "480", "720", "920", "1,000"])
            ax.set_xlim(125, 1035)
            ax.set_yticks(levels, [f"{v:.0%}" for v in levels])
            ax.set_ylim(-.2*interval, levels[-1]+.2*interval)
            ax.tick_params(labelsize=9, length=0, pad=5, colors=R.MUTED_INK)
            ax.grid(axis="y", color="#d6dce2", lw=.7)
            ax.spines[:].set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .065),
               ncol=4, frameon=False, fontsize=10)
    fig.text(.025, .035, "Cycle ends in thousands of ticks. One phase ends 2k ticks earlier. H gives the half-life in updates.",
             fontsize=10, color=R.MUTED_INK)
    R.save(fig, str(path.absolute()))


def comparisons(scores, path):
    """Exclude the descriptive 480k and 720k saves from both three-cycle means."""
    im, draw = C.canvas("Switch interval, averaging and feedback from slow weights",
                        "four recordings, three cycles and two training seeds", 978)
    bold = ImageFont.truetype(BOLD, 13)
    font = V.font(14)
    draw.text((28, 150), "Last world", fill=R.MUTED_INK, font=bold, anchor="lm")
    columns = [(d, v, 163+410*i+66*j) for i, d in enumerate(C.WORLDS) for j, v in enumerate(views("Return"))]
    for d, view, x in columns:
        draw.text((x, 150), view, font=bold, anchor="mm", fill=R.INK)
    groups = [(arm, EARLY) for arm in ("B100", "B250", "B500", "B1000", "Return", "Feedback")]
    groups.append(("Return", LATE))
    for row, (arm, period) in enumerate(groups):
        idx = [cycles(arm).index(t) for t in period]
        times = "160k, 200k and 240k" if period == EARLY else "920k, 960k and 1M"
        description = f"Switch every {BLOCKS[arm]:,} ticks    /    Cycles ending at {times} ticks"
        top = 170+102*row
        C.band(draw, top, arm, description)
        for k, (last, label) in enumerate(C.WORLDS.items()):
            y = top+42+34*k
            draw.text((28, y), label, font=font, anchor="lm", fill=R.INK)
            for d, view, x in columns:
                if view in views(arm):
                    value = scores[arm, view, last, d][:, idx].mean()
                    C.cell(draw, x, y, value, 58, last == d, font)
                else:
                    draw.text((x, y), "—", font=font, anchor="mm", fill=R.MUTED_INK)
    C.footer(im, draw, 890, [
        "Live uses the current weights. Each H gives the averaging half-life in optimizer updates.",
        "Feedback pulls Live toward H3000 after every update. Dashes mark averages excluded from that run.",
        "Seed 1 started on Breakout and seed 2 on Discs. The first save in each pair has one extra block on its last world."
    ], path)


def predictions(out, domain, exam, marks):
    if exam.seed != E.EXAMS[C.RECORDING] or E.fingerprint(exam) != marks[domain][C.RECORDING]:
        raise ValueError("Unexpected movie recording")
    e, s = (a[:N_EXAMPLES] for a in exam.regular())
    forecasts = {}
    for arm, view, cycle in MOVIE:
        pair = []
        for last in C.WORLDS:
            step = A.step_at(arm, C.SEED, cycle, last)
            records = A.records(out, arm, C.SEED, view, cycle, last, domain, marks)
            path, meta = next((p, m) for p, m in records if m["exam"] == C.RECORDING)
            with closing(A.adapter(out, arm, C.SEED, view, step)) as model:
                pair.append(C.replay(model, exam, e, s, path, meta))
        forecasts[arm, view, cycle] = np.stack(pair)
    return e, s, forecasts


def strips(width, side):
    """Display actual training time for each row, including the earlier save."""
    im = Image.new("RGB", (width, 2*C.STRIP), V.BG)
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype(BOLD, 14)
    for j, (last, world) in enumerate(C.WORLDS.items()):
        y = j*C.STRIP+C.STRIP//2
        draw.text((V.PAD, y), f"Last block on {world}", anchor="lm", font=font, fill=V.INK)
        for col, (arm, _, cycle) in enumerate(MOVIE, 1):
            x = V.PAD+col*(side+V.GAP)
            step = A.step_at(arm, C.SEED, cycle, last)
            draw.text((x, y), f"{step:,} ticks", anchor="lm", font=font, fill=V.INK)
    return np.split(np.asarray(im), 2)


def movie(exam, domain, e, s, forecasts):
    side = exam.S*C.SCALE
    y1 = V.PAD+2*V.HEAD+V.CAPTION
    y2 = y1+side+V.GAP
    key = "Yellow outlines the ball" if domain == "court" else "Green outlines food, red outlines poison"
    for i, (copy, start) in enumerate(zip(e, s, strict=True)):
        title = (f"{C.WORLDS[domain]}    /    Recording {exam.seed}, copy {copy}, tick {start}"
                 f"    /    Training seed {C.SEED}    /    Return and Feedback switch every 2,000 ticks"
                 "    /    B100 switches every 100 ticks    /    Feedback pulls Live toward H3000"
                 f"    /    H gives half-life in updates    /    {key}")
        columns = [(f"{arm} · {view} · {'early' if cycle == EARLY[-1] else 'late'}", forecasts[arm, view, cycle][:, i])
                   for arm, view, cycle in MOVIE]
        frames = V.frames(exam, [copy]*2, [start]*2, columns, real=C.HISTORY, scale=C.SCALE, title=title, hold=C.HOLD)
        for k, frame in enumerate(frames):
            if k == 0:
                upper, lower = strips(frame.shape[1], side)
            display = np.concatenate((frame[:y1], upper, frame[y1:y2], lower, frame[y2:]))
            yield display
            if k == C.HISTORY+C.HOLD+C.PRIMARY-1:
                for _ in range(C.PAUSE):
                    yield display


def both_worlds(out, marks):
    for d in C.WORLDS:
        exam = E.exam_for(A.env(d), C.RECORDING)
        yield from movie(exam, d, *predictions(out, d, exam, marks))


def render(out, mixed, images, charts_only=False):
    with np.load(out / "worlds.npz") as data:
        scores = series(data)
    trajectory(scores, images / "trajectory.png")
    comparisons(scores, images / "returns.png")
    if not charts_only:
        path = out / "videos" / "returns.mp4"
        temp = path.with_suffix(".tmp.mp4")
        count = V.write_mp4(str(temp), both_worlds(out, A.marks(mixed)), fps=C.FPS)
        if count != len(C.WORLDS)*N_EXAMPLES*(C.HISTORY+2*C.HOLD+A.TICKS[-1]+C.PAUSE):
            raise ValueError(f"Unexpected movie length of {count} frames")
        temp.replace(path)
        print(path, count, "frames", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mixed", type=Path, default=E.DATA / "exp_00170")
    p.add_argument("--images", type=Path)
    p.add_argument("--charts-only", action="store_true", help="Rebuild PNGs from worlds.npz without checkpoints")
    args = p.parse_args()
    render(args.out, args.mixed, args.images or args.out / "images", args.charts_only)
