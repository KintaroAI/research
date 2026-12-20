"""Task 00219. Plot three-way recruitment, then reproduce the first four open forecasts.

--charts-only uses skills.json and the six continuation event archives. For the
movie, use the CPU scoring thread count and the original vm-00170 directory.
"""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from auto_mask_media import FPS, HORIZON, RECORDING, SEED, TIMELINE, bold, tile
from cadence_media import TARGETS, WORLDS, band, footer
from forecast_media import heading
from learning_mask_media import EXAMPLES, Forecast, percentage
import orbit
import readme_images as R
import recruit_forecast as F
import recruit_plan as P
import wm_video as V
import worlds_eval as E


NAMES = dict(WORLDS, orbit="Orbit")
OBJECTS = dict(TARGETS, orbit="Orbit square")
RULES = ("Known", "Plain", "Hunger")
COLORS = ("#627387", "#225d90", "#b25216")
GROUPS = ("#366caa", "#e7ac4d", "#14826e")
SIDE = 256


def scores(skills, rules=RULES):
    """Join the common starting point to each of the three branches."""
    np.testing.assert_array_equal(skills["ticks"], F.TICKS)
    data = skills["scores"]
    rows = {}
    for domain in P.ROUTES:
        key = F.KINDS[domain][0]
        for seed in (1, 2):
            base = data[f"Base_s{seed}"][str(P.BRANCH)][domain][key][1]
            for rule in rules:
                branch = data[f"{rule}_s{seed}"]
                a = np.array([base, *(branch[str(step)][domain][key][1] for step in P.CHECKPOINTS)])
                if not ((0 <= a) & (a <= 1)).all():
                    raise ValueError(f"Bad accuracy for {domain} {rule} {seed}")
                rows[domain, seed, rule] = a
    return rows


def shares(events, seed, rule):
    """Pure newest rows by visit and pure final rows by source, including the whole replay history."""
    starts, choice, error = (events[k] for k in ("starts", "choice", "error"))
    if (starts.shape != (P.END-P.BRANCH, 8) or choice.shape != starts.shape
            or error.shape != (*starts.shape, 3) or not np.isin(choice, range(3)).all()):
        raise ValueError("Unexpected continuation arrays")
    np.testing.assert_array_equal(starts[:, 0], np.arange(P.BRANCH-31, P.END-31))
    if (starts < 0).any() or (starts > starts[:, :1]).any():
        raise ValueError("Bad replay origin")
    labels = P.labels(starts, seed, False)
    pure = starts//P.BLOCK == (starts+31)//P.BLOCK
    raw = error.argmin(2)
    final = slice(P.WITHDRAW-P.BRANCH, None)
    if rule == "Known":
        np.testing.assert_array_equal(choice, labels)
    else:
        np.testing.assert_array_equal(choice[:, 1:], raw[:, 1:])
        rows = final if rule in ("Hunger", "Novel") else slice(None)
        np.testing.assert_array_equal(choice[rows], raw[rows])
    result = {}
    for j, domain in enumerate(P.ROUTES):
        valid = pure & (labels == j)
        newest = valid[:, 0].copy()
        newest[:P.INTRO-P.BRANCH] = False
        bars = []
        for source in (raw, choice):
            visits = source[newest, 0].reshape(-1, P.BLOCK-31)
            bars.append(np.eye(3)[visits].mean(1))
        rates = []
        for group in (0, slice(1, None)):
            winners = raw[final, group][valid[final, group]]
            if not len(winners):
                raise ValueError(f"No final rows for {domain}")
            rates.append(np.mean(winners == j))
        result[domain] = (*bars, *rates)
    return result


def assignments(out, rules=RULES):
    result = {}
    for seed in (1, 2):
        for rule in rules:
            with np.load(out / f"{rule}_s{seed}" / "events.npz", allow_pickle=False) as events:
                for domain, row in shares(events, seed, rule).items():
                    result[domain, seed, rule] = row
    return result


def row_labels(draw, top, rules=RULES):
    for seed in (1, 2):
        y = top+44+94*(seed-1)
        if seed == 2:
            draw.line((20, y-18, 939, y-18), fill=R.GRID)
        draw.text((43, y+30), str(seed), font=bold(16), fill=R.INK, anchor="mm")
        for i, rule in enumerate(rules):
            draw.text((77, y+30*i), rule, font=bold(14), fill=COLORS[i], anchor="lm")
            yield y+30*i, seed, rule, COLORS[i]


def forecast_chart(rows, path, rules=RULES, notes=()):
    im, d = heading("Forecast accuracy 16 ticks ahead",
                    "Visible targets within two pixels, averaged over four recordings. Orbit first appears just after 244k ticks.",
                    844+23*len(notes))
    labels = ["Seed", "Rule", *(f"{step//1000}k" for step in (P.BRANCH, *P.CHECKPOINTS)), "Mean"]
    columns = [186+j*77 for j in range(9)] + [893]
    for x, label in zip([43, 105, *columns], labels):
        d.text((x, 89), label, anchor="mm", fill=R.MUTED_INK, font=bold(14))
    for j, domain in enumerate(P.ROUTES):
        top = 108+216*j
        band(d, top, OBJECTS[domain], f"Minimum accuracy for the final mean    /    {10 if j == 1 else 20}%")
        for y, seed, rule, color in row_labels(d, top, rules):
            values = rows[domain, seed, rule]
            for x, v in zip(columns, [*values, values[-2:].mean()]):
                font = bold(14) if x == columns[-1] else V.font(14)
                d.text((x, y-2), f"{v:.2%}", font=font, anchor="mm", fill=R.INK)
                d.rectangle((x-31, y+8, x+30, y+11), fill="#e0e6eb")
                if width := round(v*62):
                    d.rectangle((x-31, y+8, x-32+width, y+11), fill=color)
    footer(im, d, 761, [
        "The 240k starting state is shared within each seed. Bars span 0 to 100%. The mean covers 334k and 340k only.",
        *notes,
        f"Known uses the world label. Plain and {rules[-1]} choose the group with the lowest error on the last eight observations.",
        "Each final mean must also be within three points of Known or better. The old worlds must stay within three of 240k or better."
    ], path)


def assignment_chart(rows, path, rules=RULES, descriptions=None, notes=()):
    im, d = heading("Which group wins and which group learns?",
                    f"Each bar shows one visit after Orbit arrives. The line before visit 15 marks the end of {rules[-1]}’s forced updates.",
                    876+23*len(notes))
    for j, name in enumerate(("A    Breakout", "B    Discs", "C    Orbit")):
        x = 20+160*j
        d.rectangle((x, 84, x+21, 95), fill=GROUPS[j])
        d.text((x+32, 90), name, font=bold(14), anchor="lm", fill=R.INK)
    d.text((930, 90), "Raw wins for the expected group    /    Final 12k",
           font=bold(14), anchor="rm", fill=R.INK)
    for x, label in ((43, "Seed"), (105, "Rule"), (299, "Raw winner on newest rows"),
                     (596, "Group trained on newest rows"), (794, "Newest"), (888, "Replay")):
        d.text((x, 121), label, font=bold(14), fill=R.MUTED_INK, anchor="mm")
    for j, domain in enumerate(P.ROUTES):
        top = 140+216*j
        description = descriptions[domain] if descriptions is not None else f"Expected group    /    {'ABC'[j]}"
        band(d, top, NAMES[domain], description)
        for y, seed, rule, _ in row_labels(d, top, rules):
            raw, trained, fresh, replay = rows[domain, seed, rule]
            for left, visits in ((161, raw), (458, trained)):
                for k, share in enumerate(visits):
                    x = left+17*k+5*(k >= 14)
                    start = y+11
                    for color, height in zip(GROUPS, np.rint(22*share.cumsum()).astype(int)):
                        stop = y+11-height
                        if stop < start:
                            d.rectangle((x, stop, x+14, start-1), fill=color)
                        start = stop
                d.line((left+239, y-12, left+239, y+11), fill=R.INK, width=2)
            for x, value in ((794, fresh), (888, replay)):
                d.text((x, y), percentage(value), font=bold(14) if value >= .95 else V.font(14),
                       fill=R.INK, anchor="mm")
    footer(im, d, 793, [
        f"Raw wins use prediction errors before learning. Known always trains by label. {rules[-1]} can override only the newest row.",
        *notes,
        "Only windows contained in a single visit count. Replay includes draws from the full history, grouped by source world.",
        "Bold rates reach 95%. Recruitment requires this for every world, both row types and both seeds in the final 12k."
    ], path)


@torch.inference_mode()
def replay(out, run, domain, exam, marks, forecast=F):
    """Repeat the first full score batch for every path and verify the selector actually shown."""
    raw, winners, error = forecast.load(out, run, P.END, domain, RECORDING, marks)
    fixed = forecast.SPECS[run][0] == "Known"
    choice = np.full_like(winners, P.ROUTES.index(domain)) if fixed else winners
    e, s = exam.regular()
    rows = slice(0, E.BATCH)
    e, s = e[rows], s[rows]
    ticks = np.array(forecast.TICKS)
    truth = exam.frames[e[:, None], s[:, None]+ticks]
    paths = []
    for route in P.ROUTES:
        with closing(forecast.adapter(out, run, P.END, route)) as model:
            forecasts, _ = E.W.dreams(model, exam, e, s, HORIZON, warm=64)
        sq = E.W.sq(forecasts[:, ticks-1], truth)
        np.testing.assert_array_equal(sq, raw[route]["sq"][rows], err_msg=f"{run} {route}")
        paths.append(forecasts[:EXAMPLES].copy())
    indices = np.arange(EXAMPLES)
    selected = np.stack(paths)[choice[:EXAMPLES], indices]
    sq = E.W.sq(selected[:, ticks-1], truth[:EXAMPLES])
    np.testing.assert_array_equal(sq, raw["selected"]["sq"][:EXAMPLES], err_msg=run)
    return [Forecast(selected[i], int(choice[i]), error[i]) for i in indices]


def outline(panel, domain, exam, copy, tick):
    draw = ImageDraw.Draw(panel)
    scale = SIDE//64
    if domain != "orbit":
        V.outlines(draw, exam, copy, tick, 0, 0, scale)
        return
    x, y = exam.centres[copy, tick] - orbit.HALF
    draw.rectangle((x*scale, y*scale, (x+orbit.SIDE)*scale-1, (y+orbit.SIDE)*scale-1),
                   outline=V.RIM["ball"])


def scene(domain, exam, copy, tick, paths, rates, rules=RULES, context=None):
    """Use the same history and origin for truth and all three independently trained forecasts."""
    template = Image.new("RGB", (1280, 720), "#11161e")
    d = ImageDraw.Draw(template)
    ink, muted = V.INK, (174, 183, 195)
    text, head = V.font(18), bold(19)
    d.text((40, 35), f"{NAMES[domain]}    /    After 340k ticks", font=bold(24), fill=ink, anchor="lm")
    d.text((1240, 35), f"Seed 1    /    Recording 1001    /    Copy {copy}    /    Tick {tick}",
           anchor="rm", fill=muted, font=text)
    d.text((40, 78), "Forecast input    /    Last 24 observations", anchor="lm", fill=ink, font=head)
    d.text((1240, 78), "Newest on the right", anchor="rm", fill=muted, font=text)
    history = exam.frames[copy, tick-23:tick+1]
    for j, frame in enumerate(history):
        template.paste(tile(frame, 48), (40+j*50, 101))
    d.text((40, 181), f"Known uses the world label. Plain and {rules[-1]} choose the lowest error on the last eight observed frames.",
           font=text, fill=muted, anchor="lm")
    xs = (40, 355, 670, 985)
    d.text((xs[0], 222), "Actual world", font=head, fill=V.REAL, anchor="lm")
    d.text((xs[0], 540), f"{OBJECTS[domain]}    /    +16 hits", font=head, fill=ink, anchor="lm")
    for x, rule, forecast, rate in zip(xs[1:], rules, paths, rates):
        d.text((x, 222), f"{rule}    /    Group {'ABC'[forecast.choice]}", font=head, fill=ink, anchor="lm")
        d.text((x, 540), f"{rate:.2%}", font=head, fill=ink, anchor="lm")
    d.text((40, 580), "Hits within two pixels, averaged over four recordings for seed 1 at 340k ticks.",
           font=text, fill=muted, anchor="lm")
    if context:
        d.text((40, 616), context, font=text, fill=muted, anchor="lm")
    key = "green for food and red for poison" if domain == "discs" else "yellow for the " + (
        "ball" if domain == "court" else "square")
    d.text((1240, 662), f"True positions on forecasts    /    {key}", font=text, fill=muted, anchor="rm")
    truth = exam.frames[copy, tick+1:tick+HORIZON+1]
    for h in TIMELINE:
        im = template.copy()
        draw = ImageDraw.Draw(im)
        for x, frames in zip(xs, (truth, *(p.frames for p in paths))):
            panel = tile(frames[h-1] if h else history[-1], SIDE)
            if x != xs[0] and h:
                outline(panel, domain, exam, copy, tick+h)
            im.paste(panel, (x, 248))
        label = f"Forecast +{h} of {HORIZON}" if h else "Last observation"
        draw.text((40, 662), label, anchor="lm", font=head, fill=V.DREAM if h else V.REAL)
        draw.line((40, 691, 1240, 691), fill="#39414b", width=4)
        if h:
            draw.line((40, 691, 40+round(h*1200/HORIZON), 691), fill=V.DREAM, width=4)
        yield np.asarray(im)


def scenes(out, marks, rows, forecast, rules, draw):
    for domain in P.ROUTES:
        exam = forecast.exam_for(domain, RECORDING)
        if exam.seed != E.EXAMS[RECORDING] or E.fingerprint(exam) != marks[domain][RECORDING]:
            raise ValueError("Unexpected movie recording")
        e, s = exam.regular()
        paths = [replay(out, f"{rule}_s{SEED}", domain, exam, marks, forecast) for rule in rules]
        rates = [rows[domain, SEED, rule][-1] for rule in rules]
        for i in range(EXAMPLES):
            yield from draw(domain, exam, e[i], s[i], [p[i] for p in paths], rates)


def movie(out, marks, rows):
    return scenes(out, marks, rows, F, RULES, scene)


def write_movie(path, frames):
    temp = path.with_suffix(".tmp.mp4")
    count = V.write_mp4(str(temp), frames, fps=FPS)
    if count != len(P.ROUTES)*EXAMPLES*len(TIMELINE):
        raise ValueError(f"Unexpected movie length of {count} frames")
    temp.replace(path)
    print(path, count, "frames", flush=True)


def render(out, mixed, images, charts_only=False):
    rows = scores(json.loads((out / "skills.json").read_text()))
    assignment_chart(assignments(out), images / "assignments.png")
    forecast_chart(rows, images / "forecasts.png")
    if not charts_only:
        write_movie(out / "videos" / "recruit.mp4", movie(out, F.marks(mixed), rows))


def main(description, render):
    p = argparse.ArgumentParser(description=description)
    for arg in ("out", "mixed", "images"):
        p.add_argument("--"+arg, type=Path, required=True)
    p.add_argument("--charts-only", action="store_true")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    render(**vars(p.parse_args()))


if __name__ == "__main__":
    main(__doc__, render)
