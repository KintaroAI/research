"""Task 00216. Draw assignment and forecast charts, then replay seed 1 on recording 1001.

--charts-only reads the Auto events and skills.json. For the movie use the
original CPU scoring thread count. No world is inferred from Auto's path.
"""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw
import torch

from auto_mask_media import FPS, HORIZON, MASKS, RECORDING, SEED, SIDE, TIMELINE, bold, tile
from cadence_media import TARGETS, WORLDS, band, footer
import fixed_mask_eval as F
from forecast_media import heading
import learning_mask as M
import learning_mask_eval as L
import readme_images as R
import wm_video as V
import worlds_eval as E


ROUTES = M.T.DOMAINS     # A and B in the checkpoint format, independent of learned roles.
EXAMPLES = 4
BLUE, GOLD = "#225d90", "#e7b568"


class Forecast(NamedTuple):
    frames: np.ndarray
    choice: int
    error: np.ndarray


def percentage(value):
    """Distinguish a few exceptions in a large replay sample from an exact zero or one."""
    if 0 < value < .0001:
        return "<0.01%"
    if .9999 < value < 1:
        return ">99.99%"
    return f"{value:.2%}"


def shares(starts, choice, seed):
    """Share assigned to A by source world, counting replay at the time of the draw."""
    pure = starts // M.BLOCK == (starts + M.T.WIDTH - 1) // M.BLOCK
    source = M.labels(seed, starts)
    result = {}
    for i, domain in enumerate(ROUTES):
        keep = pure & (source == i)
        newest = choice[:, 0][keep[:, 0]]
        visits = (newest == 0).reshape(-1, M.BLOCK - M.T.WIDTH + 1).mean(1)
        final = []
        for cols in (slice(0, 1), slice(1, None)):
            selected = choice[-12000:, cols][keep[-12000:, cols]]
            if not selected.size:
                raise ValueError("No eligible windows for a final share")
            final.append((selected == 0).mean())
        result[domain] = visits, *final
    return result


def assignments(out):
    rows = {}
    for run in M.RUNS:
        start, rule, seed = M.spec(run)
        if rule == "Auto":
            with np.load(out / run / "events.npz") as events:
                origins, choice, error = (events[k] for k in ("starts", "choice", "error"))
            np.testing.assert_array_equal(origins, M.schedule(seed, M.CYCLES[start][-1]), err_msg=run)
            if error.shape != (*origins.shape, 2) or (error < 0).any():
                raise ValueError(f"Invalid errors for {run}")
            np.testing.assert_array_equal(choice, error.argmin(-1), err_msg=run)
            rows[start, seed] = shares(origins, choice, seed)
    return rows


def assignment_chart(rows, path):
    im, d = heading("Where did Auto send each training example?",
                    "Each bar shows one visit’s newest windows. Only windows entirely within one world count.", 636)
    for x, color, name in ((20, BLUE, "Half A"), (130, GOLD, "Half B")):
        d.rectangle((x, 80, x+20, 93), fill=color)
        d.text((x+29, 86), name, font=bold(14), anchor="lm", fill=R.INK)
    d.text((940, 86), "Each cycle contains one 2,000-tick visit to each world.",
           font=V.font(15), fill=R.MUTED_INK, anchor="rm")
    for group, start in enumerate(M.CYCLES):
        y = 108+229*group
        band(d, y, start, "Newest windows by cycle")
        d.text((831, y+13), "A in the final 12k ticks", font=bold(14), fill=R.INK, anchor="mm")
        for x, label in ((27, "Seed"), (81, "World"), (748, "Newest"), (854, "Replay")):
            d.text((x, y+43), label, font=V.font(14), fill=R.MUTED_INK, anchor="lm")
        n = M.CYCLES[start][-1] // (2*M.BLOCK)
        width = 540 // n
        for c in range(n):
            d.text((180+c*width+width//2, y+43), str(c+1), font=V.font(14), fill=R.MUTED_INK, anchor="mm")
        for seed in (1, 2):
            for i, domain in enumerate(ROUTES):
                visits, new, replay = rows[start, seed][domain]
                mid = y+77+38*(2*(seed-1)+i)
                d.text((44, mid), str(seed), font=bold(15), fill=R.INK, anchor="mm")
                d.text((81, mid), WORLDS[domain], font=V.font(15), fill=R.INK, anchor="lm")
                for c, share in enumerate(visits):
                    x = 182 + c*width
                    d.rectangle((x, mid-15, x+width-5, mid+14), fill=GOLD)
                    h = round(30*share)
                    if h:
                        d.rectangle((x, mid+15-h, x+width-5, mid+14), fill=BLUE)
                for x, share in ((776, new), (882, replay)):
                    d.text((x, mid), percentage(share), font=V.font(15), fill=R.INK, anchor="mm")
            if seed == 1:
                d.line((20, mid+19, 940, mid+19), fill=R.GRID)
    footer(im, d, 562, [
        "Seed 1 visits Breakout first and seed 2 visits Discs first. Each visit has 1,969 newest windows from just that world.",
        "Replay counts draws in the final 12,000 ticks, including windows originally seen earlier in training."
    ], path)


def phase_means(skills):
    """Each score already weights recordings equally. Group checkpoints by the last visit."""
    np.testing.assert_array_equal(skills["ticks"], F.TICKS)
    rows = {}
    for run in M.RUNS:
        start, rule, seed = M.spec(run)
        for last in ROUTES:
            phase = 0 if last == ROUTES[seed-1] else 1
            steps = M.checkpoints(start)[phase::2]
            for domain in ROUTES:
                field = E.KINDS[domain][0]
                values = [skills["scores"][run][str(t)][domain][field] for t in steps]
                a = np.asarray(values, dtype=float)
                if a.shape != (3, len(F.TICKS)) or not ((a >= 0) & (a <= 1)).all():
                    raise ValueError(f"Unexpected {domain} scores for {run}")
                rows[start, seed, last, domain, rule] = a[:, F.TICKS.index(16)].mean()
    for item in skills["decisions"]:
        key = tuple(item[f] for f in ("start", "seed", "last", "domain"))
        for rule in ("Known", "Auto"):
            np.testing.assert_allclose(rows[*key, rule], item[rule.lower()], rtol=0, atol=1e-12)
        if item["start"] == "Warm":
            domain = item["domain"]
            previous = skills["previous"][str(item["seed"])][domain][E.KINDS[domain][0]]
            reference = previous[F.TICKS.index(16)]
            np.testing.assert_allclose(reference, item["previous"], rtol=0, atol=1e-12)
        else:
            reference = item["floor"]
        if not 0 <= reference <= 1:
            raise ValueError("Invalid reference")
        rows[*key, "Reference"] = reference
    return rows


def forecast_chart(rows, path):
    im, d = heading("Forecast accuracy 16 ticks ahead",
                    "Visible targets within two pixels. The four recordings and three sampled cycles have equal weight.", 612)
    labels = (("Known", "#627387"), ("Auto", BLUE), ("Reference", "#b67b1b"))
    for j, domain in enumerate(ROUTES):
        d.text((375+j*384, 90), TARGETS[domain], font=bold(17), fill=R.INK, anchor="mm")
    for i, start in enumerate(M.CYCLES):
        y = 111+204*i
        band(d, y, start, ("Reference is the original vm-00199 score at 240k ticks." if start == "Warm"
                           else "Reference is the minimum required accuracy for Auto."))
        for x, label in ((45, "Seed"), (125, "Last visit")):
            d.text((x, y+44), label, font=V.font(14), fill=R.MUTED_INK, anchor="mm")
        for seed in (1, 2):
            for k, last in enumerate(ROUTES):
                mid = y+73+35*(2*(seed-1)+k)
                d.text((45, mid), str(seed), font=bold(15), fill=R.INK, anchor="mm")
                d.text((125, mid), WORLDS[last], font=V.font(15), fill=R.INK, anchor="mm")
                for j, domain in enumerate(ROUTES):
                    for c, (rule, color) in enumerate(labels):
                        x = 259+384*j+116*c
                        if seed == 1 and k == 0:
                            d.text((x, y+44), rule, font=V.font(14), fill=R.MUTED_INK, anchor="mm")
                        share = rows[start, seed, last, domain, rule]
                        d.text((x, mid), f"{share:.2%}", font=bold(14) if rule == "Auto" else V.font(15),
                               fill=R.INK, anchor="mm")
                        d.rectangle((x-50, mid+10, x+49, mid+14), fill="#e0e6eb")
                        width = round(100*share)
                        if width:
                            d.rectangle((x-50, mid+10, x-51+width, mid+14), fill=color)
    footer(im, d, 529, [
        "All bars run from 0 to 100%. Known uses the world label. Auto chooses the half with lower past prediction error.",
        "Auto may trail Known by up to three percentage points in each row. The same margin applies to the Warm reference."
    ], path)


@torch.inference_mode()
def replay(out, run, domain, exam, marks):
    """Reproduce the first score batch. Check both paths and the choice at every measured horizon."""
    start, rule, _ = M.spec(run)
    step = M.cycles(start)[-1]
    raw, choice, error = L.load(out, run, step, domain, RECORDING, marks)
    expected = error.argmin(-1) if rule != "Known" else np.full(len(choice), ROUTES.index(domain))
    np.testing.assert_array_equal(choice, expected, err_msg=run)
    e, s = exam.regular()
    for key in (*ROUTES, "selected"):
        for field, reference in (("e", e), ("s", s), ("ticks", F.TICKS)):
            np.testing.assert_array_equal(raw[key][field], reference, err_msg=run)
    rows = slice(0, E.BATCH)
    e, s = e[rows], s[rows]
    ticks = np.array(F.TICKS)
    truth = exam.frames[e[:, None], s[:, None]+ticks]
    paths = []
    for route in ROUTES:
        with closing(L.adapter(out, run, step, route)) as model:
            forecasts, _ = E.W.dreams(model, exam, e, s, HORIZON, warm=64)
        sq = E.W.sq(forecasts[:, ticks-1], truth)
        np.testing.assert_array_equal(sq, raw[route]["sq"][rows], err_msg=f"{run} {route}")
        paths.append(forecasts[:EXAMPLES].copy())
    indices = np.arange(EXAMPLES)
    selected = np.stack(paths)[choice[:EXAMPLES], indices]
    sq = E.W.sq(selected[:, ticks-1], truth[:EXAMPLES])
    np.testing.assert_array_equal(sq, raw["selected"]["sq"][:EXAMPLES], err_msg=run)
    return [Forecast(selected[i], int(choice[i]), error[i]) for i in indices]


def scene(start, domain, exam, copy, tick, known, auto):
    """Show the common input, then the two independent selected forecasts beside the truth."""
    template = Image.new("RGB", (1280, 720), "#11161e")
    d = ImageDraw.Draw(template)
    ink, muted = V.INK, (174, 183, 195)
    text, head = V.font(18), bold(19)
    description = "24,000 more ticks" if start == "Warm" else "60,000 ticks from scratch"
    d.text((40, 35), f"{WORLDS[domain]}    /    {start}    /    {description}",
           anchor="lm", fill=ink, font=bold(24))
    d.text((1240, 35), f"Seed 1    /    Recording 1001    /    Copy {copy}    /    Tick {tick}",
           anchor="rm", fill=muted, font=text)
    d.text((40, 78), "Forecast input    /    Last 24 observations", anchor="lm", fill=ink, font=head)
    d.text((1240, 78), "Newest on the right", anchor="rm", fill=muted, font=text)
    history = exam.frames[copy, tick-23:tick+1]
    for j, frame in enumerate(history):
        template.paste(tile(frame, 48), (40+j*50, 101))
    d.text((40, 181), f"Auto squared pixel error on the last 8 frames    /    A   {auto.error[0]:,}"
           f"    /    B   {auto.error[1]:,}", font=text, fill=muted, anchor="lm")
    d.text((1240, 181), "Lower error wins. Ties go to A.", font=text, fill=muted, anchor="rm")
    labels = ("Actual world", f"Known    /    Supplied half {MASKS[known.choice]}",
              f"Auto    /    Selected half {MASKS[auto.choice]}")
    for j, label in enumerate(labels):
        d.text((40+j*408, 226), label, anchor="lm", fill=V.REAL if j == 2 else ink, font=head)
    key = "yellow for the ball" if domain == "court" else "green for food and red for poison"
    d.text((1240, 662), f"True positions on forecasts     /     {key}", anchor="rm", font=text, fill=muted)
    truth = exam.frames[copy, tick+1:tick+HORIZON+1]
    for h in TIMELINE:
        im = template.copy()
        draw = ImageDraw.Draw(im)
        for j, frames in enumerate((truth, known.frames, auto.frames)):
            panel = tile(frames[h-1] if h else history[-1], SIDE)
            if j and h:
                V.outlines(ImageDraw.Draw(panel), exam, copy, tick+h, 0, 0, SIDE//64)
            im.paste(panel, (40+408*j, 250))
        label = f"Forecast +{h} of {HORIZON}" if h else "Last observation"
        draw.text((40, 662), label, anchor="lm", font=head, fill=V.DREAM if h else V.REAL)
        draw.line((40, 691, 1240, 691), fill="#39414b", width=4)
        if h:
            draw.line((40, 691, 40+round(h*1200/HORIZON), 691), fill=V.DREAM, width=4)
        yield np.asarray(im)


def movie(out, marks):
    for domain in ROUTES:
        exam = E.exam_for(F.env(domain), RECORDING)
        if exam.seed != E.EXAMS[RECORDING] or E.fingerprint(exam) != marks[domain][RECORDING]:
            raise ValueError("Unexpected movie recording")
        e, s = exam.regular()
        for start in M.CYCLES:
            known, auto = [replay(out, f"{start}{rule}_s{SEED}", domain, exam, marks) for rule in ("Known", "Auto")]
            for i in range(EXAMPLES):
                yield from scene(start, domain, exam, e[i], s[i], known[i], auto[i])


def render(out, mixed, previous, images, charts_only=False):
    skills = json.loads((out / "skills.json").read_text())
    assignment_chart(assignments(out), images / "assignments.png")
    forecast_chart(phase_means(skills), images / "forecasts.png")
    if charts_only:
        return
    marks = F.marks(mixed)
    np.testing.assert_equal(skills["previous"], L.prior(previous, marks))
    path = out / "videos" / "learning.mp4"
    temp = path.with_suffix(".tmp.mp4")
    count = V.write_mp4(str(temp), movie(out, marks), fps=FPS)
    if count != len(M.CYCLES)*len(ROUTES)*EXAMPLES*len(TIMELINE):
        raise ValueError(f"Unexpected movie length of {count} frames")
    temp.replace(path)
    print(path, count, "frames", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "mixed", "previous", "images"):
        p.add_argument("--"+arg, type=Path, required=True)
    p.add_argument("--charts-only", action="store_true")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    render(**vars(p.parse_args()))
