"""Task 00221. Compare frozen feedforward interventions at the same observed starts.

Read seed 1's hidden_1_{court,discs,orbit}.npz archives. The sheet shows the
first two origins at +16, the movie the first four over all 16 future frames.
Both display accuracy across the entire open recording, including misses.
"""
import argparse
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw

from auto_mask_media import FPS, RECORDING, SEED, bold, tile
from forecast_media import heading
import readme_images as R
from recruit_media import NAMES, outline
import spare_forecast as F
import wm_video as V


MODES = ("dense", "half", "local", "global", "random")
LABELS = ("Dense", "Local", "Local", "Global", "Fixed random")
KEPT = ("100%", "50%", "10.4%", "10.4%", "10.4%")
TARGETS = dict(court="Ball", discs="Food", orbit="Square")
EXAMPLES, HORIZON = 4, 16
TIMELINE = (0,)*6 + tuple(h for h in range(1, HORIZON+1) for _ in range(2)) + (HORIZON,)*10


class Sample(NamedTuple):
    domain: str
    exam: object
    origins: list
    forecasts: list
    rates: list


def sample(out, domain):
    """Match the movie to the scored +16 frames and keep the original eligibility denominator."""
    path = out / f"hidden_{SEED}_{domain}.npz"
    exam = F.exam_for(domain, RECORDING)
    e, s = exam.regular()
    if exam.seed != 1001 or len(e) != 256 or s.min() < 23 or s.max()+HORIZON >= exam.T:
        raise ValueError("Expected complete histories and targets on recording 1001")
    forecasts, rates = [], []
    with np.load(path, allow_pickle=False) as data:
        expected = dict(seed=SEED, domain=domain, target=F.KINDS[domain][0], step=340000,
                        recording=exam.seed, frames_hash=F.E.fingerprint(exam), horizon=HORIZON,
                        e=e, s=s, group=48)
        for key, values in expected.items():
            np.testing.assert_array_equal(data[key], values, err_msg=str(path))
        modes = data["modes"].astype(str).tolist()
        eligible, hits = data["eligible"], data["hits"]
        shape = (2 if domain == "discs" else 1, len(e))
        if (sorted(modes) != sorted(MODES) or eligible.shape != shape or not eligible.any()
                or hits.shape != (len(MODES), *shape) or eligible.dtype != bool or hits.dtype != bool
                or (hits & ~eligible).any()):
            raise ValueError(f"Invalid scores at {path}")
        np.testing.assert_array_equal(data["keep"][[modes.index(m) for m in MODES]], [768, 384, 80, 80, 80])
        for mode in MODES:
            frames, final = data[mode], data[mode+"_last"]
            if (frames.shape != (EXAMPLES, HORIZON, 64, 64) or final.shape != (len(e), 64, 64)
                    or frames.dtype != np.uint8 or final.dtype != np.uint8):
                raise ValueError(f"Invalid {mode} forecasts at {path}")
            np.testing.assert_array_equal(frames[:, -1], final[:EXAMPLES], err_msg=f"{path} {mode}")
            forecasts.append(frames)
            rates.append(hits[modes.index(mode)].sum()/eligible.sum())
    return Sample(domain, exam, list(zip(e[:EXAMPLES], s[:EXAMPLES])), forecasts, rates)


def sheet(samples, path):
    im, d = heading("Forecasts 16 ticks ahead with fewer active channels",
                    "Frozen specialists at 340k ticks    /    Seed 1    /    Recording 1001    /    First two starts of copy 0", 1122)
    xs = [120+137*j for j in range(6)]
    headings = [("Channels", "kept"), ("Actual", "world"), *zip(LABELS, KEPT)]
    for x, (label, fraction) in zip([65, *(x+64 for x in xs)], headings):
        d.text((x, 87), label, font=bold(15), anchor="mm", fill=R.INK)
        d.text((x, 109), fraction, font=V.font(15), anchor="mm", fill=R.MUTED_INK)
    for i, item in enumerate(samples):
        top = 129+304*i
        d.rectangle((20, top, 939, top+29), fill="#eaf0f4")
        d.text((27, top+15), NAMES[item.domain], font=bold(15), anchor="lm", fill=R.INK)
        d.text((xs[0]+64, top+15), TARGETS[item.domain]+" hits", font=V.font(15), anchor="mm", fill=R.INK)
        for x, rate in zip(xs[1:], item.rates):
            d.text((x+64, top+15), f"{rate:.2%}", font=bold(15), anchor="mm", fill="#245475")
        for j, (copy, tick) in enumerate(item.origins[:2]):
            y = top+35+134*j
            d.text((27, y+53), "Start tick", font=V.font(15), anchor="lm", fill=R.MUTED_INK)
            d.text((27, y+76), str(tick), font=bold(16), anchor="lm", fill=R.INK)
            actual = item.exam.frames[copy, tick+HORIZON]
            for x, frame in zip(xs, [actual, *(a[j, -1] for a in item.forecasts)]):
                im.paste(tile(frame, 128), (x, y))
    notes = [
        "Hit rates count visible targets within two pixels at +16 over all 256 starts. Missing predictions count as failures.",
        "Local keeps the 24 or 5 largest magnitudes per group of 48. Global keeps the top 80 of 768. Random keeps 80 fixed channels.",
        "The mask acts at each position in all six feedforward blocks. All channels are computed before masking. No retraining."
    ]
    for j, line in enumerate(notes):
        d.text((20, 1052+22*j), line, font=V.font(14), fill=R.MUTED_INK)
    R.fit(im, str(path.absolute()))


def scene(item, index):
    """Left to right, top row then bottom row, matching the sheet's column order."""
    copy, tick = item.origins[index]
    template = Image.new("RGB", (1280, 720), "#11161e")
    d = ImageDraw.Draw(template)
    ink, muted = V.INK, (174, 183, 195)
    d.text((32, 31), f"{NAMES[item.domain]}    /    Frozen forecasts", font=bold(24), anchor="lm", fill=ink)
    d.text((1248, 31), f"Seed 1    /    340k ticks    /    Recording 1001    /    Copy {copy}    /    Start tick {tick}",
           font=V.font(18), anchor="rm", fill=muted)
    history = item.exam.frames[copy, tick-23:tick+1]
    for j, frame in enumerate(history):
        template.paste(tile(frame, 44), (32+46*(j % 6), 103+46*(j//6)))
    for y, label in ((78, "24 observed frames"), (320, f"{TARGETS[item.domain]} hits at +16"),
                     (418, "Channels kept"), (571, "True positions")):
        d.text((32, y), label, font=bold(19), anchor="lm", fill=ink)
    for y, label in ((350, "Within two pixels across"), (374, "all 256 starts in this recording"),
                     (449, "Local keeps 24 or 5 of 48"), (473, "by magnitude in each group."),
                     (503, "Global keeps the top 80 of 768."), (527, "Random keeps 80 fixed.")):
        d.text((32, y), label, font=V.font(17), anchor="lm", fill=muted)
    legend = (("food", "Food"), ("poison", "Poison")) if item.domain == "discs" else (
        ("ball", TARGETS[item.domain]),)
    for j, (color, label) in enumerate(legend):
        x = 32+132*j
        d.rectangle((x, 596, x+16, 612), outline=V.RIM[color], width=2)
        d.text((x+27, 604), label, font=V.font(17), anchor="lm", fill=muted)
    places = [(360+310*(j % 3), 103+300*(j//3)) for j in range(6)]
    labels = ["Actual world", "Dense", "Local 50%", "Local 10.4%", "Global 10.4%", "Random 10.4%"]
    for j, ((x, y), label) in enumerate(zip(places, labels)):
        d.text((x, y-23), label, font=bold(16), anchor="lm", fill=ink if j else V.REAL)
        if j:
            d.text((x+256, y-23), f"{item.rates[j-1]:.2%}", font=bold(16), anchor="rm", fill=V.DREAM)
    actual = item.exam.frames[copy, tick+1:tick+HORIZON+1]
    videos = [actual, *(a[index] for a in item.forecasts)]
    for h in TIMELINE:
        im = template.copy()
        for j, ((x, y), frames) in enumerate(zip(places, videos)):
            panel = tile(frames[h-1] if h else history[-1], 256)
            if h and j:
                outline(panel, item.domain, item.exam, copy, tick+h)
            im.paste(panel, (x, y))
        draw = ImageDraw.Draw(im)
        label = f"Forecast +{h} of {HORIZON}" if h else "Last observation"
        draw.text((32, 686), label, font=bold(19), anchor="lm", fill=V.DREAM if h else V.REAL)
        draw.line((360, 686, 1236, 686), fill="#39414b", width=4)
        if h:
            draw.line((360, 686, 360+round(876*h/HORIZON), 686), fill=V.DREAM, width=4)
        yield np.asarray(im)


def render(out, images):
    samples = [sample(out, domain) for domain in TARGETS]
    sheet(samples, images / "hidden.png")
    path = out / "videos" / "hidden.mp4"
    temp = path.with_suffix(".tmp.mp4")
    frames = (f for item in samples for i in range(EXAMPLES) for f in scene(item, i))
    count = V.write_mp4(str(temp), frames, fps=FPS)
    if count != len(samples)*EXAMPLES*len(TIMELINE):
        raise ValueError(f"Unexpected movie length of {count} frames")
    temp.replace(path)
    print(path, count, "frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "images"):
        parser.add_argument("--"+arg, type=Path, required=True)
    render(**vars(parser.parse_args()))
