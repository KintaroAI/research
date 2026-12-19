"""Task 00215. Chart saved path choices and replay fixed forecasts at the first switch.

The chart needs only the eight choice records and the recording fingerprints.
The movie also checks the forecasts against the raw scoring archives.
"""
import argparse
from contextlib import ExitStack, closing
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

import auto_mask as A
import auto_mask_forecast as F
from clip_media import BOLD
import readme_images as R
import wm_video as V


NAMES = ("Breakout", "Discs")
MASKS = ("A", "B")
BLUE, ORANGE = "#36719e", "#bc490b"
SEED, RECORDING = 1, "work"
FPS, HORIZON, SIDE = 12, 32, 384
TIMELINE = (0,)*6 + tuple(range(1, 17)) + (16,)*6 + tuple(range(17, 33)) + (32,)*4


def responses(traces, route):
    """Align switched visits by the first observation of the new world. Exclude startup."""
    visits = []
    for choice in traces:
        if choice.shape != (A.E.W.COPIES, A.LENGTH):
            raise ValueError("Unexpected trace shape")
        blocks = choice.reshape(len(choice), -1, A.VISIT)[:, 1:]
        copy, visit = np.indices(blocks.shape[:2])
        visits.append(blocks[(copy+visit+1) % 2 == route])
    paths = np.concatenate(visits)
    if not np.isin(paths, [0, 1]).all():
        raise ValueError("Missing choice after a switch")
    correct = paths == route
    runs = np.lib.stride_tricks.sliding_window_view(correct, 8, axis=1).all(axis=-1)
    by = np.logical_or.accumulate(runs, axis=1)
    return correct.mean(0), by.mean(0), len(paths)


def bold(size):
    return ImageFont.truetype(BOLD, size)


def chart(records, image):
    """One panel per direction and seed. Pool all copies and open recordings."""
    im = Image.new("RGB", (960, 640), R.SURFACE)
    d = ImageDraw.Draw(im)
    d.text((20, 12), "Mask choices after a hidden switch", font=bold(23), fill=R.INK)
    d.text((20, 48), "992 switches per direction and training seed across four recordings. Initial visits are excluded.",
           font=V.font(15), fill=R.MUTED_INK)
    d.rectangle((21, 82, 43, 94), fill=BLUE)
    d.text((53, 88), "Correct mask at this observation", anchor="lm", font=V.font(15), fill=R.INK)
    d.line((416, 88, 442, 88), width=3, fill=ORANGE)
    d.text((453, 88), "Eight correct choices in a row started by this point",
           anchor="lm", font=V.font(15), fill=R.INK)
    for col, route in enumerate((1, 0)):
        x = 67 + col*472
        d.text((x+174, 125), f"{NAMES[1-route]}  →  {NAMES[route]}", font=bold(18), anchor="mm", fill=R.INK)
        for row, seed in enumerate((1, 2)):
            traces = [records[seed, name][0] for name in A.E.EXAMS]
            at, by, n = responses(traces, route)
            if n != 992:
                raise ValueError("Unexpected number of switches")
            top = 182+row*206
            d.text((x-46, top-26), f"Seed {seed}", font=bold(15), anchor="lm", fill=R.INK)
            d.text((x+383, top-26), f"Run by 16   {by[15]:.2%}     Correct over 32–125   {at[31:].mean():.3%}",
                   font=V.font(13), anchor="rm", fill=R.MUTED_INK)
            for percent in (0, 50, 100):
                y = top+120-round(percent*1.2)
                d.text((x-7, y), f"{percent}%", anchor="rm", font=V.font(12), fill=R.MUTED_INK)
                d.line((x, y, x+383, y), fill="#d6dbdf")
            line = []
            for i in range(32):
                mid = x+6+12*i
                height = round(120*at[i])
                if height:
                    d.rectangle((mid-5, top+120-height, mid+4, top+119), fill=BLUE)
                line.append((mid, top+120-round(120*by[i])))
                if i == 0 or (i+1) % 4 == 0:
                    d.text((mid, top+135), str(i+1), anchor="mm", font=V.font(13), fill=R.MUTED_INK)
            d.line(line, fill=R.SURFACE, width=5)
            d.line(line, fill=ORANGE, width=3)
    d.text((480, 559), "Observation in the new world", font=bold(15), anchor="mm", fill=R.INK)
    d.line((20, 582, 940, 582), fill=R.GRID)
    d.text((20, 590), "A run can be confirmed seven observations after it begins. Its start is shown retrospectively.",
           font=V.font(14), fill=R.MUTED_INK)
    d.text((20, 612), "Targets   /   A run by observation 16 on 95% of switches and 99% correct choices over observations 32–125.",
           font=V.font(14), fill=R.MUTED_INK)
    R.fit(im, str(image.absolute()))


def verify(path, meta, index, e, s, g, frames, truth):
    """Check the movie row and all three measured horizons against the saved errors."""
    raw, _ = F.load(path, meta)
    for field, expected in (("e", e), ("s", s), ("g", g), ("ticks", A.F.TICKS)):
        np.testing.assert_array_equal(raw[field], expected, err_msg=str(path))
    h = np.asarray(A.F.TICKS)-1
    np.testing.assert_array_equal(raw["sq"][index], A.E.W.sq(frames[h], truth[h]), err_msg=str(path))


@torch.inference_mode()
def examples(out, previous, mixed, record):
    """Replay only the original batches containing the chosen copy and first switch."""
    choice, error = record
    archived, meta = F.inputs(out, previous, mixed, SEED, RECORDING, verify_weights=True)
    np.testing.assert_array_equal(archived, choice)
    pair = A.exams(mixed, RECORDING)
    stream = A.stream(pair)
    with ExitStack() as stack:
        models = [stack.enter_context(closing(A.F.adapter(previous, "Routed", SEED, A.STEP, domain=d)))
                  for d in A.ROUTES]
        for copy in (0, 1):
            route = 1-copy
            domain = A.ROUTES[route]
            exam = pair[domain]
            for offset in A.OFFSETS:
                e, s, g = F.starts(domain, offset)
                index, = np.flatnonzero((e == copy) & (g == A.VISIT+offset))
                t, local = g[index], s[index]
                history = stream[copy, t-23:t+1]
                truth = stream[copy, t+1:t+HORIZON+1]
                np.testing.assert_array_equal(truth, exam.frames[copy, local+1:local+HORIZON+1])
                selected = int(choice[copy, t])
                start = index // A.E.BATCH * A.E.BATCH
                group = slice(start, start+A.E.BATCH)
                paths = {}
                for r in dict.fromkeys((route, selected)):
                    forecasts = F.predictions(models[r], stream, e[group], g[group])
                    paths[r] = forecasts[index-start].copy()
                for arm, path, marker in F.records(out, meta, domain, offset):
                    if arm in (domain, "auto"):
                        frames = paths[route if arm == domain else selected]
                        verify(path, marker, index, e, s, g, frames, truth)
                yield (exam, copy, local, offset, selected, error[copy, t], history, truth, paths)


def tile(frame, size):
    return Image.fromarray(frame).resize((size, size), Image.NEAREST).convert("RGB")


def scene(exam, copy, local, offset, selected, errors, history, truth, paths):
    """Show the actual mixed history above each pair of fixed-mask rollouts."""
    route = 1-copy
    fresh = min(offset+1, A.CONTEXT)
    matching = selected == route
    ink, muted = V.INK, (174, 183, 195)
    status = (126, 220, 174) if matching else (255, 165, 107)
    template = Image.new("RGB", (1280, 720), "#11161e")
    d = ImageDraw.Draw(template)
    text = V.font(18)
    head = bold(19)
    d.text((40, 35), f"{NAMES[copy]}  →  {NAMES[route]}     /     Observation {offset+1}",
           anchor="lm", fill=ink, font=bold(26))
    d.text((1240, 35), f"Seed 1    /    Recording 1001    /    Copy {copy}    /    First switch",
           anchor="rm", fill=muted, font=text)
    d.text((40, 78), "Forecast input    /    Last 24 observations", anchor="lm", fill=ink, font=head)
    d.text((1240, 78), f"{fresh} of 24 from {NAMES[route]}    /    Newest on the right",
           anchor="rm", fill=muted, font=text)
    for j, frame in enumerate(history):
        left = 40+j*50
        template.paste(tile(frame, 48), (left, 101))
        d.line((left, 152, left+47, 152), width=3, fill=V.REAL if j >= 24-fresh else "#657080")
    rmse = np.sqrt(errors / (A.RECENT*64**2))
    d.text((40, 182), f"Pixel RMSE on the last 8 observations     /     A · Breakout   {rmse[0]:.2f}"
           f"     /     B · Discs   {rmse[1]:.2f}", anchor="lm", font=text, fill=muted)
    d.text((1240, 182), "Correct mask" if matching else "Wrong mask", font=head, fill=status, anchor="rm")
    labels = ("Actual world", f"Known mask    /    {MASKS[route]} · {NAMES[route]}",
              f"Selected mask    /    {MASKS[selected]} · {NAMES[selected]}")
    for j, label in enumerate(labels):
        d.text((40+j*408, 226), label, anchor="lm", fill=status if j == 2 else ink, font=head)
    key = "yellow for the ball" if route == 0 else "green for food and red for poison"
    d.text((1240, 662), f"True positions on forecasts     /     {key}",
           anchor="rm", font=text, fill=muted)
    for h in TIMELINE:
        im = template.copy()
        draw = ImageDraw.Draw(im)
        for j, frames in enumerate((truth, paths[route], paths[selected])):
            x, y = 40+408*j, 250
            panel = tile(frames[h-1] if h else history[-1], SIDE)
            if j and h:
                V.outlines(ImageDraw.Draw(panel), exam, copy, local+h, 0, 0, SIDE//64)
            im.paste(panel, (x, y))
        label = f"Forecast +{h} of {HORIZON}" if h else "Last observation"
        draw.text((40, 662), label, anchor="lm", font=head, fill=V.DREAM if h else V.REAL)
        draw.line((40, 691, 1240, 691), fill="#39414b", width=4)
        if h:
            draw.line((40, 691, 40+round(h*1200/HORIZON), 691), fill=V.DREAM, width=4)
        yield np.asarray(im)


def movie(out, previous, mixed, record):
    for example in examples(out, previous, mixed, record):
        yield from scene(*example)


def render(out, previous, mixed, image, chart_only=False):
    records = {(seed, name): A.read(out, mixed, seed, name) for seed in (1, 2) for name in A.E.EXAMS}
    chart(records, image)
    if chart_only:
        return
    path = out / "videos" / "automatic.mp4"
    temp = path.with_suffix(".tmp.mp4")
    count = V.write_mp4(str(temp), movie(out, previous, mixed, records[SEED, RECORDING]), fps=FPS)
    if count != 2*len(A.OFFSETS)*len(TIMELINE):
        raise ValueError(f"Unexpected movie length of {count} frames")
    temp.replace(path)
    print(path, count, "frames", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "previous", "mixed", "image"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--chart-only", action="store_true")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    render(**vars(p.parse_args()))
