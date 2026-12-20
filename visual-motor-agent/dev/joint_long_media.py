"""Task 00218. Show persistence after 60k and compare both models on matched examples."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from auto_mask_media import FPS, HORIZON, MASKS, RECORDING, SEED, SIDE, TIMELINE, bold, tile
from cadence_media import TARGETS, WORLDS, band, footer
import fixed_mask_eval as F
from forecast_media import heading
import learning_mask as M
from learning_mask_media import BLUE, EXAMPLES, ROUTES, percentage, replay
import readme_images as R
import wm_video as V
import worlds_eval as E


START, END, INTERVAL = 60000, 240000, 12000
RULES = {"Known": "Known", "C": "Joint"}


def breaks(seed, origins, choice, error):
    """Count departures from the original roles, binned by update tick, including replay."""
    extension = END - START
    if (origins.shape != (END-M.T.WIDTH+1, M.T.BATCH) or choice.shape != origins.shape
            or error.shape != (*origins.shape, 2) or (error < 0).any()):
        raise ValueError("Invalid training events")
    starts = origins[-extension:]
    routes = choice[-extension:]
    np.testing.assert_array_equal(routes, error[-extension:].argmin(-1), err_msg="Expected raw winners")
    pure = starts // M.BLOCK == (starts + M.T.WIDTH - 1) // M.BLOCK
    world = M.labels(seed, starts)
    wrong = routes != world
    rows = {}
    for index, domain in enumerate(ROUTES):
        for label, cols in (("New", slice(0, 1)), ("Replay", slice(1, None))):
            eligible = (world[:, cols] == index) & pure[:, cols]
            miss = eligible & wrong[:, cols]
            n, k = [a.reshape(extension//INTERVAL, -1).sum(1) for a in (eligible, miss)]
            if not np.all(n > 0):
                raise ValueError("Missing examples in an interval")
            rows[domain, label] = n, k
    return rows


def assignments(out):
    rows = {}
    for seed in (1, 2):
        with np.load(out / f"LongC_s{seed}" / "events.npz") as data:
            origins = data["starts"]
            np.testing.assert_array_equal(origins, M.schedule(seed, END))
            rows[seed] = breaks(seed, origins, data["choice"], data["error"])
    return rows


def assignment_chart(rows, path):
    im, d = heading("Did the two halves keep their roles after 60k ticks?",
                    "Joint training runs only. Each cell counts windows sent to the other half during a 12k interval.", 576)
    colors = ("#d0e6e4", "#ffe2ad", "#963a2a")
    for x, label, color in zip((22, 230, 514), ("No errors", "Errors, still at least 95% correct",
                                                "Below 95% correct"), colors):
        d.rectangle((x, 81, x+17, 94), fill=color)
        d.text((x+25, 87), label, font=V.font(14), anchor="lm", fill=R.INK)
    for seed, y in ((1, 111), (2, 306)):
        band(d, y, f"Seed {seed}", f"{WORLDS[ROUTES[seed-1]]} first     /     Numbers above cells are interval ends in thousands of ticks")
        for x, header in ((66, "World"), (144, "Source"), (802, "Windows"), (899, "Last 12k")):
            d.text((x, y+44), header, font=V.font(14), fill=R.MUTED_INK, anchor="mm")
        for j, t in enumerate(range(START+INTERVAL, END+1, INTERVAL)):
            d.text((204+j*38, y+44), str(t//1000), font=V.font(13), fill=R.MUTED_INK, anchor="mm")
        for i, ((domain, label), (n, k)) in enumerate(rows[seed].items()):
            mid = y+72+i*31
            d.text((26, mid), WORLDS[domain], font=bold(14), fill=R.INK, anchor="lm")
            d.text((144, mid), label, font=V.font(14), fill=R.INK, anchor="mm")
            for j, (total, missed) in enumerate(zip(n, k)):
                x = 204 + j*38
                level = 0 if missed == 0 else 1 if 20*missed <= total else 2
                d.rectangle((x-17, mid-13, x+17, mid+13), fill=colors[level])
                if missed:
                    d.text((x, mid), str(missed), font=V.font(10 if missed >= 10000 else 13),
                           fill=R.SURFACE if level == 2 else R.INK, anchor="mm")
            d.text((802, mid), f"{n.sum():,}", font=V.font(15), fill=R.INK, anchor="mm")
            rate = (n[-1] - k[-1]) / n[-1]
            d.text((899, mid), percentage(rate), font=bold(14), fill=R.INK, anchor="mm")
    footer(im, d, 497, [
        "Half A serves Breakout and half B serves Discs. Only windows from a single world count. Replay is grouped by draw time.",
        "Window totals cover 60k to 240k. The last column shows the share sent to the original half in the final 12k ticks."
    ], path)


def scores(out, known, joint):
    """Include the previous endpoint exactly once. Check the later phases in both orders."""
    data = {}
    for root in (known, joint, out):
        data[root] = json.loads((root / "skills.json").read_text())
        np.testing.assert_array_equal(data[root]["ticks"], F.TICKS)
    result = {}
    idx = F.TICKS.index(16)
    for rule, root in (("Known", known), ("C", joint)):
        for seed in (1, 2):
            long = f"Long{rule}_s{seed}"
            cold = f"Cold{rule}_s{seed}"
            for domain in ROUTES:
                field = E.KINDS[domain][0]
                initial = data[root]["scores"][cold][str(START)][domain][field][idx]
                later = data[out]["scores"][long]
                values = [later[str(t)][domain][field][idx] for t in M.checkpoints("Long")]
                if len(values) != 6 or not all(0 <= v <= 1 for v in [initial, *values]):
                    raise ValueError(f"Invalid score for {long}")
                for i, last in enumerate(ROUTES):
                    expected = data[out]["phases"][long][last][domain][field][idx]
                    np.testing.assert_allclose(np.mean(values[(i ^ (seed-1))::2]), expected, rtol=0, atol=1e-12)
                result[domain, seed, rule] = np.array([initial, *values])
    return result


def forecast_chart(values, path):
    im, d = heading("Forecast accuracy 16 ticks ahead",
                    "Targets within two pixels. Each checkpoint averages four recordings. Bars span 0 to 100%.", 615)
    steps = [START, *M.checkpoints("Long")]
    for col, step in enumerate(steps):
        d.text((207+col*100, 93), f"{step//1000}k", font=bold(15), fill=R.INK, anchor="mm")
    d.text((24, 93), "Training ticks", font=bold(15), fill=R.INK, anchor="lm")
    d.text((901, 93), "Mean", font=bold(15), fill=R.INK, anchor="mm")
    for domain, y in zip(ROUTES, (116, 330)):
        band(d, y, TARGETS[domain], "")
        for seed in (1, 2):
            row = y+55+(seed-1)*89
            d.text((28, row+21), f"Seed {seed}", font=bold(14), fill=R.INK, anchor="lm")
            for j, (rule, color) in enumerate((("Known", "#617586"), ("C", BLUE))):
                mid = row+40*j
                d.text((95, mid), RULES[rule], font=bold(14), fill=color, anchor="lm")
                scores = values[domain, seed, rule]
                for col, v in enumerate([*scores, scores[1:].mean()]):
                    x = 207+100*col if col < len(steps) else 901
                    d.text((x, mid), f"{v:.1%}", font=bold(15) if col == len(steps) else V.font(15),
                           anchor="mm", fill=R.INK)
                    d.rectangle((x-38, mid+12, x+37, mid+17), fill=R.GRID)
                    width = round(76*v)
                    if width:
                        d.rectangle((x-38, mid+12, x-39+width, mid+17), fill=color)
            if seed == 1:
                d.line((24, row+69, 936, row+69), fill=R.GRID)
        for x in (257, 854):
            d.line((x, y+35, x, y+204), fill=R.GRID)
    footer(im, d, 543, [
        "Known uses the world label. Joint chooses by recent prediction error. The mean excludes the 60k starting point.",
        "Seed 1 ends each pair on Discs and seed 2 ends on Breakout. Each preceding checkpoint follows the other world."
    ], path)


def scene(exam, domain, copy, origin, step, forecasts, rates):
    template = Image.new("RGB", (1280, 720), "#11161e")
    d = ImageDraw.Draw(template)
    ink, muted = V.INK, (174, 183, 195)
    text, head = V.font(18), bold(20)
    d.text((40, 36), f"{WORLDS[domain]}    /    {step:,} training ticks", anchor="lm", fill=ink, font=bold(26))
    d.text((1240, 36), f"Seed 1    /    Recording 1001    /    Copy {copy}    /    Tick {origin}",
           anchor="rm", fill=muted, font=text)
    d.text((40, 81), "Last 24 observations", anchor="lm", fill=ink, font=head)
    d.text((1240, 81), "Newest on the right", anchor="rm", fill=muted, font=text)
    history = exam.frames[copy, origin-23:origin+1]
    for j, frame in enumerate(history):
        template.paste(tile(frame, 48), (40+j*50, 101))
    d.text((40, 186), "Actual world", anchor="lm", font=head, fill=ink)
    d.text((40, 216), "Observed continuation", anchor="lm", font=text, fill=muted)
    for x, model, rule, rate in zip((448, 856), forecasts, RULES, rates, strict=True):
        via = "World label" if rule == "Known" else "Recent error"
        d.text((x, 186), RULES[rule], anchor="lm", font=head, fill=ink if rule == "Known" else V.REAL)
        d.text((x, 216), f"{via}    /    Half {MASKS[model.choice]}", anchor="lm", font=text, fill=muted)
        d.text((x+SIDE, 186), f"{rate:.2%} at +16", anchor="rm", font=head, fill=ink)
    key = "yellow for the ball" if domain == "court" else "green for food and red for poison"
    d.text((1240, 642), f"True positions on forecasts    /    {key}", anchor="rm", font=text, fill=muted)
    d.text((1240, 675), f"{TARGETS[domain]} within two pixels at +16, averaged across four recordings.",
           anchor="rm", font=text, fill=muted)
    truth = exam.frames[copy, origin+1:origin+HORIZON+1]
    for h in TIMELINE:
        im = template.copy()
        draw = ImageDraw.Draw(im)
        for j, frames in enumerate((truth, forecasts[0].frames, forecasts[1].frames)):
            panel = tile(frames[h-1] if h else history[-1], SIDE)
            if h and j:
                V.outlines(ImageDraw.Draw(panel), exam, copy, origin+h, 0, 0, SIDE//64)
            im.paste(panel, (40+408*j, 235))
        label = f"Forecast +{h} of {HORIZON}" if h else "Last observation"
        draw.text((40, 658), label, anchor="lm", font=head, fill=V.DREAM if h else V.REAL)
        draw.line((40, 695, 1240, 695), fill="#39414b", width=4)
        if h:
            draw.line((40, 695, 40+round(h*1200/HORIZON), 695), fill=V.DREAM, width=4)
        yield np.asarray(im)


def movie(out, known, joint, marks, values):
    for domain in ROUTES:
        exam = E.exam_for(F.env(domain), RECORDING)
        if exam.seed != E.EXAMS[RECORDING] or E.fingerprint(exam) != marks[domain][RECORDING]:
            raise ValueError("Unexpected movie recording")
        e, s = exam.regular()
        before = [replay(root, f"Cold{rule}_s{SEED}", domain, exam, marks)
                  for rule, root in (("Known", known), ("C", joint))]
        after = [replay(out, f"Long{rule}_s{SEED}", domain, exam, marks) for rule in RULES]
        for i in range(EXAMPLES):
            for batches, step, index in ((before, START, 0), (after, END, -1)):
                rates = [values[domain, SEED, rule][index] for rule in RULES]
                yield from scene(exam, domain, e[i], s[i], step, [b[i] for b in batches], rates)


def render(out, previous, mixed, known, joint, images, charts_only=False):
    values = scores(out, known, joint)
    forecast_chart(values, images / "forecasts.png")
    assignment_chart(assignments(out), images / "assignments.png")
    if charts_only:
        return
    partition = (previous / "mask.bin").read_bytes()
    if any((root / "mask.bin").read_bytes() != partition for root in (out, known, joint)):
        raise ValueError("Mismatched mask")
    path = out / "videos" / "joint.mp4"
    temp = path.with_suffix(".tmp.mp4")
    count = V.write_mp4(str(temp), movie(out, known, joint, F.marks(mixed), values), fps=FPS)
    if count != 2*len(ROUTES)*EXAMPLES*len(TIMELINE):
        raise ValueError(f"Unexpected frame count {count}")
    temp.replace(path)
    print(path, count, "frames", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "previous", "mixed", "known", "joint", "images"):
        p.add_argument("--"+arg, type=Path, required=True)
    p.add_argument("--charts-only", action="store_true")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    render(**vars(p.parse_args()))
