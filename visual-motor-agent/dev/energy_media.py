"""Task 00217. Compare raw wins and training assignments, then replay the leading rule.

The charts use selection.json, the training events and the forecast scores. The
movie also checks the saved CPU scoring batches. Use the scoring thread count.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from auto_mask_media import FPS, HORIZON, MASKS, RECORDING, SEED, TIMELINE, bold, tile
from cadence_media import SAME, OTHER, TARGETS, WORLDS, band, cell, footer
import fixed_mask_eval as F
from forecast_media import heading
import learning_mask as M
import learning_mask_eval as L
from learning_mask_media import BLUE, EXAMPLES, GOLD, ROUTES, percentage, replay, shares
import readme_images as R
import wm_video as V
import worlds_eval as E


RULES = {"Known": "Known", "Auto": "Auto", "A": "Fatigue", "B": "Hunger", "C": "Joint start",
         "D": "Combined", "E": "Replay veto", "F": "Surprise"}
BOTH = "#70747a"
SIDE = 256


def name(rule):
    return f"{rule}   {RULES[rule]}" if rule in M.ENERGY_RULES else RULES[rule]


def visits(start, seed, origins, choice, error):
    """Breakout and Discs in a fixed display order, independent of visit order."""
    if (choice.shape != origins.shape or error.shape != (*choice.shape, 2)
            or not np.isin(choice, [0, 1, 2]).all() or (error < 0).any()):
        raise ValueError("Invalid training data")
    raw = error.argmin(-1)
    np.testing.assert_array_equal(choice[-12000:], raw[-12000:], err_msg="Help after withdrawal")
    by_world = shares(origins, raw, seed)
    court, discs = (np.array(by_world[d][1:]) for d in ROUTES)
    minimum = min(court.min(), 1 - discs.max())
    if start == "Cold":
        minimum = max(minimum, min(1 - court.max(), discs.min()))
    # Newest windows are consecutive. Removing the initial observations from each
    # visit excludes exactly those windows crossing a switch, in both orders.
    width = M.BLOCK - M.T.WIDTH + 1
    pure = origins[:, 0] % M.BLOCK < width
    fresh = choice[:, 0][pure].reshape(-1, 2, width)
    rows = []
    for i, domain in enumerate(ROUTES):
        a = by_world[domain][0]
        wins = np.stack((a, 1-a, np.zeros_like(a)), axis=1)
        trained = fresh[:, i ^ (seed-1)]
        counts = (trained[:, :, None] == np.arange(3)).mean(axis=1)
        rows.append([wins, counts])
    return np.asarray(rows), minimum


def assignments(out, control, groups):
    result = {}
    for start, rules in groups.items():
        for seed in (1, 2):
            expected = M.schedule(seed, M.CYCLES[start][-1])
            for rule in ("Auto", *rules):
                run = f"{start}{rule}_s{seed}"
                root = control if rule == "Auto" else out
                with np.load(root / run / "events.npz") as data:
                    np.testing.assert_array_equal(data["starts"], expected, err_msg=run)
                    result[start, rule, seed] = visits(start, seed, expected, data["choice"], data["error"])
    return result


def bars(draw, x, mid, rows):
    """Two stacked bars per cycle. The divider precedes the final three cycles."""
    n = rows.shape[1]
    width = 150 // n
    for row, series in enumerate(rows):
        for i, proportions in enumerate(series):
            left = x + i*width + 3*(i >= n-3)
            bottom = mid + 20*row - 2
            for color, height in zip((BLUE, GOLD, BOTH), np.rint(18*proportions.cumsum()).astype(int)):
                top = mid + 20*row - 1 - height
                if top <= bottom:
                    draw.rectangle((left, top, left+width-2, bottom), fill=color)
                bottom = top-1
    split = x + (n-3)*width
    draw.line((split, mid-20, split, mid+19), fill=R.INK, width=2)


def assignment_chart(rows, groups, path):
    count = sum(len(arms)+1 for arms in groups.values())
    im, d = heading("Which half wins, and which half learns?",
                    "Each cycle shows the newest windows from Breakout above those from Discs. Mixed windows are excluded.",
                    314 + count*48)
    for x, color, label in ((20, BLUE, "Half A"), (135, GOLD, "Half B"), (250, BOTH, "Both train")):
        d.rectangle((x, 80, x+20, 93), fill=color)
        d.text((x+29, 86), label, font=bold(14), anchor="lm", fill=R.INK)
    d.text((940, 86), "Black line    /    The final three cycles use raw error alone",
           font=V.font(14), fill=R.MUTED_INK, anchor="rm")
    d.text((20, 139), "Training rule", font=V.font(14), fill=R.MUTED_INK, anchor="lm")
    for i, x in enumerate((156, 554)):
        d.text((x+150, 116), f"Seed {i+1}   ·   {WORLDS[ROUTES[i]]} first", font=bold(15), anchor="mm", fill=R.INK)
        for offset, label in ((76, "Raw wins"), (239, "Trained on"), (350, "Min")):
            d.text((x+offset, 139), label, font=V.font(14), anchor="mm", fill=R.MUTED_INK)
    y = 154
    for start, rules in groups.items():
        n = M.CYCLES[start][-1] // 4000
        band(d, y, "From scratch" if start == "Cold" else "Pretrained",
             f"{n} cycles of 4,000 ticks each     /     Training time runs left to right")
        y += 32
        for rule in ("Auto", *rules):
            mid = y+23
            d.text((20, mid), name(rule), font=bold(14), fill=R.INK, anchor="lm")
            for seed, x in enumerate((156, 554), 1):
                pair, minimum = rows[start, rule, seed]
                for j in (0, 1):
                    bars(d, x+163*j, mid, pair[:, j])
                d.text((x+350, mid), percentage(minimum), font=V.font(14), fill=R.INK, anchor="mm")
            y += 48
    footer(im, d, y+4, [
        "Raw wins use lower prediction error. Training can go to a different half. Auto uses raw wins throughout.",
        "Min is the lowest share routed to the intended half over the last 12k ticks across both worlds, new and replayed.",
        "From scratch, either half can take Breakout. Pretrained runs must keep half A on Breakout. The target is 95%."
    ], path)


def accuracies(out, control, groups):
    """Retain both seeds and both phases. The movie uses only the final checkpoint."""
    scores = {}
    for base in (control, out):
        data = json.loads((base / "skills.json").read_text())
        np.testing.assert_array_equal(data["ticks"], F.TICKS)
        for start, arms in groups.items():
            for rule in (("Known", "Auto") if base == control else arms):
                for seed in (1, 2):
                    run = f"{start}{rule}_s{seed}"
                    for domain in ROUTES:
                        field = E.KINDS[domain][0]
                        index = F.TICKS.index(16)
                        values = np.array([data["scores"][run][str(t)][domain][field][index]
                                           for t in M.checkpoints(start)])
                        if values.shape != (6,) or not ((0 <= values) & (values <= 1)).all():
                            raise ValueError(f"Invalid +16 scores for {run}")
                        for j, last in enumerate(ROUTES):
                            rate = values[(j ^ (seed-1))::2].mean()
                            expected = data["phases"][run][last][domain][field][index]
                            np.testing.assert_allclose(rate, expected, rtol=0, atol=1e-12, err_msg=run)
                            scores[start, rule, seed, domain, last] = rate
                        scores[start, rule, seed, domain, "final"] = values[-1]
    return scores


def forecast_chart(scores, groups, path):
    count = sum(len(arms)+2 for arms in groups.values())
    im, d = heading("Accuracy 16 ticks ahead by most recent world",
                    "Targets within two pixels. Both training seeds are shown separately. Scores average four recordings and three cycles.",
                    292 + count*37)
    for i, domain in enumerate(ROUTES):
        x = 151 + 400*i
        d.text((x+194, 88), TARGETS[domain], font=bold(17), fill=R.INK, anchor="mm")
        for seed in (1, 2):
            d.text((x+94+200*(seed-1), 113), f"Seed {seed}", font=bold(14), fill=R.INK, anchor="mm")
            for j, last in enumerate(ROUTES):
                d.text((x+47+200*(seed-1)+94*j, 136), WORLDS[last], font=V.font(14), anchor="mm",
                       fill=SAME if last == domain else OTHER)
    d.text((20, 136), "Last visit", font=V.font(14), fill=R.MUTED_INK, anchor="lm")
    y = 152
    for start, arms in groups.items():
        band(d, y, "From scratch" if start == "Cold" else "Pretrained",
             "Sampled at " + ", ".join(f"{t//1000}k" for t in M.checkpoints(start)) + " ticks")
        y += 33
        for rule in ("Known", "Auto", *arms):
            d.text((20, y+15), name(rule), font=bold(14), anchor="lm", fill=R.INK)
            for i, domain in enumerate(ROUTES):
                for seed in (1, 2):
                    for j, last in enumerate(ROUTES):
                        x = 198 + 400*i + 200*(seed-1) + 94*j
                        value = scores[start, rule, seed, domain, last]
                        cell(d, x, y+12, value, 78, last == domain, V.font(15))
            y += 37
    footer(im, d, y+4, [
        "Bars run from 0 to 100%. Blue follows a visit to the target’s world. Orange follows a visit to the other world.",
        "Known uses world labels. Every other rule chooses the forecast by raw error. Auto also uses raw error to train."
    ], path)


def scene(start, domain, exam, copy, tick, rule, forecasts, rates):
    """Play the same forecast origin in all columns. Draw actual positions only on forecasts."""
    template = Image.new("RGB", (1280, 720), "#11161e")
    d = ImageDraw.Draw(template)
    ink, muted = V.INK, (174, 183, 195)
    text, head = V.font(18), bold(19)
    description = "60k ticks from scratch" if start == "Cold" else "Pretrained + 24k ticks"
    d.text((40, 36), f"{WORLDS[domain]}    /    {description}", anchor="lm", fill=ink, font=bold(25))
    d.text((1240, 36), f"Seed 1    /    Recording 1001    /    Copy {copy}    /    Tick {tick}",
           anchor="rm", fill=muted, font=text)
    d.text((40, 81), "Last 24 observations", anchor="lm", fill=ink, font=head)
    d.text((1240, 81), "Newest on the right", anchor="rm", fill=muted, font=text)
    history = exam.frames[copy, tick-23:tick+1]
    for j, frame in enumerate(history):
        template.paste(tile(frame, 48), (40+j*50, 101))
    xs = (40, 355, 670, 985)
    labels = ("Actual world", "Known", "Auto", f"Rule {rule}   /   {RULES[rule]}")
    d.text((40, 220), "Observed continuation", anchor="lm", font=text, fill=muted)
    for j, x in enumerate(xs):
        d.text((x, 190), labels[j], anchor="lm", fill=V.REAL if j == 3 else ink, font=bold(20))
        if j:
            via = "World label" if j == 1 else "Raw error"
            d.text((x, 220), f"{via}    /    Half {MASKS[forecasts[j-1].choice]}", anchor="lm", font=text, fill=muted)
            d.text((x, 540), f"{rates[j-1]:.2%}", anchor="lm", font=bold(24), fill=V.REAL if j == 3 else ink)
    d.text((40, 540), f"{TARGETS[domain]} at +16", anchor="lm", font=head, fill=ink)
    d.text((40, 577), "Accuracy within two pixels at this checkpoint, averaged across four recordings.",
           anchor="lm", font=text, fill=muted)
    d.line((40, 610, 1240, 610), fill="#39414b", width=2)
    key = "yellow for the ball" if domain == "court" else "green for food and red for poison"
    d.text((1240, 652), f"True positions on forecasts    /    {key}", anchor="rm", font=text, fill=muted)
    truth = exam.frames[copy, tick+1:tick+HORIZON+1]
    for h in TIMELINE:
        im = template.copy()
        draw = ImageDraw.Draw(im)
        for j, x in enumerate(xs):
            frames = forecasts[j-1].frames if j else truth
            panel = tile(frames[h-1] if h else history[-1], SIDE)
            if h and j:
                V.outlines(ImageDraw.Draw(panel), exam, copy, tick+h, 0, 0, SIDE//64)
            im.paste(panel, (x, 248))
        label = f"Forecast +{h} of {HORIZON}" if h else "Last observation"
        draw.text((40, 652), label, anchor="lm", font=head, fill=V.DREAM if h else V.REAL)
        draw.line((40, 689, 1240, 689), fill="#39414b", width=4)
        if h:
            draw.line((40, 689, 40+round(h*1200/HORIZON), 689), fill=V.DREAM, width=4)
        yield np.asarray(im)


def movie(out, control, marks, rule, scores):
    for domain in ROUTES:
        exam = E.exam_for(F.env(domain), RECORDING)
        if exam.seed != E.EXAMS[RECORDING] or E.fingerprint(exam) != marks[domain][RECORDING]:
            raise ValueError("Unexpected movie recording")
        e, s = exam.regular()
        for start in ("Cold", "Warm"):
            runs = ("Known", "Auto", rule)
            batches = [replay(base, f"{start}{r}_s{SEED}", domain, exam, marks)
                       for base, r in zip((control, control, out), runs)]
            rates = [scores[start, r, SEED, domain, "final"] for r in runs]
            for i in range(EXAMPLES):
                yield from scene(start, domain, exam, e[i], s[i], rule, [b[i] for b in batches], rates)


def render(out, mixed, previous, control, images, charts_only=False):
    selection = json.loads((out / "selection.json").read_text())
    warm = selection["warm"]
    if not 1 <= len(warm) <= 2 or len(set(warm)) != len(warm) or not set(warm) <= set(M.ENERGY_RULES):
        raise ValueError("Expected one or two distinct selected rules")
    groups = {"Cold": M.ENERGY_RULES, "Warm": warm}
    scores = accuracies(out, control, groups)
    training = assignments(out, control, groups)
    for rule in M.ENERGY_RULES:
        displayed = [training["Cold", rule, seed][1] for seed in (1, 2)]
        np.testing.assert_allclose(displayed, selection["minima"][rule], rtol=0, atol=1e-12)
    assignment_chart(training, groups, images / "assignments.png")
    forecast_chart(scores, groups, images / "forecasts.png")
    if charts_only:
        return
    marks = F.marks(mixed)
    np.testing.assert_equal(json.loads((out / "skills.json").read_text())["previous"], L.prior(previous, marks))
    path = out / "videos" / "energy.mp4"
    temp = path.with_suffix(".tmp.mp4")
    count = V.write_mp4(str(temp), movie(out, control, marks, warm[0], scores), fps=FPS)
    if count != len(M.CYCLES)*len(ROUTES)*EXAMPLES*len(TIMELINE):
        raise ValueError(f"Unexpected movie length of {count} frames")
    temp.replace(path)
    print(path, count, "frames", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "mixed", "previous", "control", "images"):
        p.add_argument("--"+arg, type=Path, required=True)
    p.add_argument("--charts-only", action="store_true")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    render(**vars(p.parse_args()))
