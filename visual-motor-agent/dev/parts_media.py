"""Task 00208. Compare fixed restorations from two ages of the same run.

    ./venv/bin/python -Bu parts_media.py --out DIR --previous DIR/../exp_00190 --mixed DIR/../exp_00170 --images DIR/images

Use --charts-only to rebuild parts.png from worlds.npz and decisions.json.
The movie checks all five saved image errors and shows the first 32 ticks.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from clip_media import BOLD
import consolidation_media as C
from forecast_media import heading
import parts as P
import readme_images as R
import wm_measures as W
import wm_video as V
import worlds_eval as E
from worlds_media import scenes


PARTS = ("Encoder", "Predictor", "Decoder")
SINGLES = ("FUU", "UFU", "UUF")
MOVIE = ("FFF", *SINGLES, "UUU")
RECORDING, SEED = "work", 1
PRIMARY, HORIZON = 16, 32
HISTORY, HOLD, PAUSE, FPS = 24, 4, 8, 12
SCALE, STRIP = 4, 24
COLORS = ("#215e93", "#af4c0b")


def restoration(mask):
    if mask == "FFF":
        return "All three"
    choices = [part for part, source in zip(PARTS, mask, strict=True) if source == "F"]
    return " + ".join(choices).capitalize() if choices else "None"


def storage(decisions):
    """A full restoration keeps one extra copy of all three parts."""
    orders = [{mask: decisions[first][mask]["extra"] for mask in P.MASKS} for first in P.C.ORDERS]
    counts, other = orders
    if counts != other or any(type(counts[k]) is not int or counts[k] <= 0 for k in SINGLES):
        raise ValueError("Inconsistent module sizes")
    for mask, extra in counts.items():
        expected = sum(counts[part] for part, flag in zip(SINGLES, mask, strict=True) if flag == "F")
        if extra != expected:
            raise ValueError(f"Inconsistent storage for {mask}")
    return {mask: extra/counts["FFF"] for mask, extra in counts.items()}


def series(data):
    """Average over recordings and seeds for presentation only. Keep both checkpoint ages."""
    np.testing.assert_array_equal(data["steps"], P.STEPS)
    np.testing.assert_array_equal(data["ticks"], E.TICKS)
    scores = {}
    for first in P.C.ORDERS:
        for mask in P.MASKS:
            for d in E.DOMAINS:
                key = f"{first}_{mask}_{d}_{E.KINDS[d][0]}"
                a = data[key]
                if (a.shape != (len(E.EXAMS), 2, len(P.STEPS), len(E.TICKS))
                        or not ((0 <= a) & (a <= 1)).all()):
                    raise ValueError(f"Unexpected scores for {key}")
                if mask == "FFF":
                    np.testing.assert_array_equal(a[:, :, 0], a[:, :, 1], err_msg=key)
                scores[first, mask, d] = a[..., E.TICKS.index(PRIMARY)].mean((0, 1))
    return scores


def chart(scores, extra, path):
    im, draw = heading("Forecast accuracy after restoring parts of the earlier model",
                       "Within two pixels at +16    /    Four recordings and two training seeds    /    Ticks since the switch", 670)
    bold = ImageFont.truetype(BOLD, 14)
    text = V.font(14)
    for x, label in ((24, "Mask"), (96, "Frozen parts"), (260, "Extra")):
        draw.text((x, 156), label, font=bold, fill=R.INK, anchor="lm")
    for g, first in enumerate(P.C.ORDERS):
        old, new = C.domains(first)
        left = 318 + 314*g
        draw.text((left+151, 93), f"{C.NAMES[old]} to {C.NAMES[new]}", font=ImageFont.truetype(BOLD, 17),
                  fill=R.INK, anchor="mm")
        for j, domain in enumerate((old, new)):
            x = left+154*j
            target = E.KINDS[domain][0]
            label = "Original" if j == 0 else "New"
            draw.text((x+73, 123), f"{label} · {target}", font=bold, fill=COLORS[j], anchor="mm")
            for k, step in enumerate(P.STEPS):
                draw.text((x+35+76*k, 156), f"{step//1000}k", font=bold if k else text, fill=R.INK, anchor="mm")
    for r, mask in enumerate(P.MASKS):
        y = 194 + 47*r
        if mask in ("FFF", "UUU"):
            draw.rectangle((20, y-19, 939, y+22), fill="#eef1f4")
        if r == 4:
            draw.line((20, y-21, 939, y-21), fill=R.GRID)
        for i, flag in enumerate(mask):
            x = 24+22*i
            draw.rectangle((x, y-10, x+19, y+11), fill="#72458a" if flag == "F" else "#dfe5ea")
            draw.text((x+10, y), flag, font=bold, anchor="mm", fill="white" if flag == "F" else R.INK)
        draw.text((96, y), restoration(mask), font=text, fill=R.INK, anchor="lm")
        draw.text((303, y), f"{extra[mask]:.1%}", font=text, fill=R.INK, anchor="rm")
        for g, first in enumerate(P.C.ORDERS):
            for j, d in enumerate(C.domains(first)):
                for k, value in enumerate(scores[first, mask, d]):
                    x = 353+314*g+154*j+76*k
                    draw.text((x, y), f"{value:.1%}", font=bold if k else text, fill=R.INK, anchor="mm")
                    draw.rectangle((x-32, y+11, x+31, y+16), fill="#dde3e8")
                    width = round(value*64)
                    if width:
                        draw.rectangle((x-32, y+11, x-33+width, y+16), fill=COLORS[j])
    draw.line((20, 566, 940, 566), fill=R.GRID)
    notes = [
        "The letters indicate encoder, predictor and decoder in order. F uses weights from the switch. U uses the updated weights.",
        "Extra counts frozen parameters kept alongside the updated model, as a percentage of one full model.",
        "Bars run from 0 to 100%. Bold values are the 20k means. The decision rule checks recordings and seeds separately."
    ]
    for i, note in enumerate(notes):
        draw.text((20, 581+24*i), note, font=text, fill=R.MUTED_INK)
    R.fit(im, str(path.absolute()))


@torch.inference_mode()
def replay(model, exam, e, s, path, meta):
    """Decode in the same batches and for the same horizon as the archived score."""
    if not E.complete(path, meta):
        raise ValueError(f"Incomplete movie source at {path}")
    copies, starts = exam.regular()
    with np.load(path.with_suffix(".npz")) as raw:
        for key, value in (("e", copies), ("s", starts), ("ticks", E.TICKS)):
            np.testing.assert_array_equal(raw[key], value, err_msg=str(path))
        sq = raw["sq"]
    lookup = {key: i for i, key in enumerate(zip(copies, starts, strict=True))}
    indices = np.array([lookup[key] for key in zip(e, s, strict=True)])
    batch = meta["batch"]
    clips = np.empty((len(e), HORIZON, exam.S, exam.S), np.uint8)
    offsets = np.asarray(E.TICKS)
    truth = exam.frames[e[:, None], s[:, None]+offsets]
    for group in np.unique(indices // batch):
        begin = group*batch
        rows = slice(begin, begin+batch)
        frames, _ = W.dreams(model, exam, copies[rows], starts[rows], E.TICKS[-1], warm=64)
        chosen = (indices // batch) == group
        images = frames[indices[chosen]-begin]
        errors = W.sq(images[:, offsets-1], truth[chosen])
        np.testing.assert_array_equal(errors, sq[indices[chosen]], err_msg=str(path))
        clips[chosen] = images[:, :HORIZON]
    return clips


def predictions(out, previous, domain, exam, marks):
    if exam.seed != E.EXAMS[RECORDING] or E.fingerprint(exam) != marks[domain][RECORDING]:
        raise ValueError("Unexpected movie recording")
    e, s, captions = scenes(exam)
    forecasts = {}
    step = P.STEPS[-1]
    for first in P.C.ORDERS:
        hashes = P.sources(previous, first, SEED, step)
        for mask in MOVIE:
            records = P.records(out, previous, first, mask, SEED, step, domain, marks, hashes)
            path, meta = next((p, m) for p, m in records if m["exam"] == RECORDING)
            model = P.adapter(previous, first, mask, SEED, step)
            try:
                forecasts[first, mask] = replay(model, exam, e, s, path, meta)
            finally:
                model.close()
    return e, s, captions, forecasts


def labels(mask):
    return {"FFF": "All frozen", "UUU": "All updated"}.get(mask, f"Frozen {restoration(mask).lower()}")


def strips(width, side, domain):
    """Keep the training direction beside each row, above the observed or forecast pixels."""
    im = Image.new("RGB", (width, 2*STRIP), V.BG)
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype(BOLD, 13)
    for j, first in enumerate(P.C.ORDERS):
        old, new = C.domains(first)
        task = "Original" if domain == old else "New"
        y = j*STRIP+STRIP//2
        draw.text((V.PAD, y), f"{C.NAMES[old]} to {C.NAMES[new]}   /   {task}", font=font, fill=V.INK, anchor="lm")
        for col, mask in enumerate(MOVIE, 1):
            x = V.PAD + col*(side+V.GAP)
            for part, flag, offset in zip(PARTS, mask, (0, 80, 170), strict=True):
                color = (219, 175, 253) if flag == "F" else (168, 192, 208)
                draw.text((x+offset, y), part, font=font, fill=color, anchor="lm")
    return np.split(np.asarray(im), 2)


def movie(exam, domain, e, s, captions, forecasts):
    side = exam.S*SCALE
    y1 = V.PAD + 2*V.HEAD + V.CAPTION
    y2 = y1 + side + V.GAP
    for i, (copy, start, caption) in enumerate(zip(e, s, captions, strict=True)):
        title = (f"{C.NAMES[domain]}    /    {caption}    /    Recording {exam.seed}, copy {copy}, tick {start}"
                 f"    /    Training seed {SEED}    /    F is frozen at the switch (purple)    /    U is updated for 20k ticks")
        columns = [(f"{mask} · {labels(mask)}", np.stack([forecasts[first, mask][i] for first in P.C.ORDERS]))
                   for mask in MOVIE]
        frames = V.frames(exam, [copy]*2, [start]*2, columns, real=HISTORY, scale=SCALE, title=title, hold=HOLD)
        for k, frame in enumerate(frames):
            if k == 0:
                upper, lower = strips(frame.shape[1], side, domain)
            display = np.concatenate((frame[:y1], upper, frame[y1:y2], lower, frame[y2:]))
            yield display
            if k == HISTORY+HOLD+PRIMARY-1:
                for _ in range(PAUSE):
                    yield display


def both_worlds(out, previous, marks):
    for d in ("court", "discs"):
        exam = E.exam_for(P.C.env(d), RECORDING)
        yield from movie(exam, d, *predictions(out, previous, d, exam, marks))


def render(out, previous, mixed, images, charts_only=False):
    with np.load(out / "worlds.npz") as data:
        scores = series(data)
    extra = storage(json.loads((out / "decisions.json").read_text()))
    chart(scores, extra, images / "parts.png")
    if not charts_only:
        path = out / "videos" / "parts.mp4"
        temp = path.with_suffix(".tmp.mp4")
        count = V.write_mp4(str(temp), both_worlds(out, previous, P.C.marks(mixed)), fps=FPS)
        if count != 8*(HISTORY+2*HOLD+HORIZON+PAUSE):
            raise ValueError(f"Unexpected movie length of {count} frames")
        temp.replace(path)
        print(path, count, "frames", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--previous", type=Path, default=E.DATA / "exp_00190")
    p.add_argument("--mixed", type=Path, default=E.DATA / "exp_00170")
    p.add_argument("--images", type=Path)
    p.add_argument("--charts-only", action="store_true")
    args = p.parse_args()
    render(args.out, args.previous, args.mixed, args.images or args.out / "images", args.charts_only)
