"""Task 00209. Compare the archived gate with gates using compressed memories.

    ./venv/bin/python -Bu compressed_media.py --out DIR --previous DIR/../exp_00190 --mixed DIR/../exp_00170 --gates DIR/../exp_00192 --images DIR/images

Use --charts-only to rebuild compressed.png from worlds.npz alone. The movie
checks the saved 100-frame rollouts before showing their first 32 ticks.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from clip_media import BOLD
import compressed as P
import compressed_tables as T
import consolidation_eval as A
import consolidation_media as C
from forecast_media import heading
import gate as G
import gate_eval
import readme_images as R
import wm_measures as W
import wm_video as V
import worlds_eval as E
from worlds_media import scenes


PRIMARY, HORIZON = 16, 32
SEED, RECORDING = 1, "work"
WATCH, HOLD, FPS = G.CONTEXT + G.RECENT, 4, 12
SCALE, STRIP = 4, 24
RAW, GATE, CURRENT = "#76468c", "#006d58", "#215e93"


def series(data):
    """Recordings and training seeds have equal weight. Drop tests use individual pairs."""
    np.testing.assert_array_equal(data["ticks"], E.TICKS)
    sizes = np.asarray(data["sizes"])
    if (sizes.shape != (len(T.FORMATS),) or not np.issubdtype(sizes.dtype, np.integer)
            or (sizes <= 0).any() or (sizes > sizes[0]).any()):
        raise ValueError("Unexpected memory sizes")
    shape = (len(E.EXAMS), len(C.SEEDS))
    rows = {}
    for first in A.ORDERS:
        for fmt in T.FORMATS:
            for d in C.domains(first):
                values = []
                for mode in ("Raw", "Gate", "fast"):
                    suffix = "fast" if mode == "fast" else f"{mode}_{E.KINDS[d][0]}"
                    key = f"{first}_{fmt}_{d}_{suffix}"
                    a = data[key]
                    if (a.shape != (shape if mode == "fast" else (*shape, len(E.TICKS)))
                            or not ((0 <= a) & (a <= 1)).all()):
                        raise ValueError(f"Unexpected scores for {key}")
                    values.append((a if mode == "fast" else a[..., E.TICKS.index(PRIMARY)]).mean())
                rows[first, fmt, d] = values
    return rows, dict(zip(T.FORMATS, sizes/sizes[0], strict=True)), T.decisions(data)


def chart(rows, storage, results, path):
    im, draw = heading("Forecasting with a smaller copy of the earlier model",
                       "Within two pixels at +16    /    20k ticks after switching    /    Four recordings and two training seeds", 805)
    bold = ImageFont.truetype(BOLD, 14)
    font = V.font(14)
    metrics = ((216, "Raw", RAW), (298, "Gate", GATE), (400, "Used current", CURRENT))
    for i, first in enumerate(A.ORDERS):
        top = 85+293*i
        old, new = C.domains(first)
        draw.rectangle((20, top, 939, top+31), fill="#eaf0f4")
        for x, text in ((101, f"{C.NAMES[old]} to {C.NAMES[new]}"), (321, f"Original · {E.KINDS[old][0]}"),
                        (611, f"New · {E.KINDS[new][0]}"), (852, "Gate vs Full")):
            draw.text((x, top+15), text, fill=R.INK, font=bold, anchor="mm")
        for x, text in ((55, "Format"), (138, "Extra"), (805, "Max drop"), (900, "≤ 3 pts")):
            draw.text((x, top+53), text, fill=R.INK, font=bold, anchor="mm")
        for j in range(2):
            for x, label, color in metrics:
                draw.text((x+290*j, top+53), label, fill=color, font=bold, anchor="mm")
        for r, fmt in enumerate(T.FORMATS):
            y = top+81+36*r
            draw.text((24, y), fmt, fill=R.INK, font=bold, anchor="lm")
            draw.text((138, y), f"{storage[fmt]:.1%}", fill=R.INK, font=font, anchor="mm")
            for j, d in enumerate((old, new)):
                for (x, label, color), v in zip(metrics, rows[first, fmt, d], strict=True):
                    center = x+290*j
                    width = 98 if label == "Used current" else 68
                    left = center - width//2
                    if label == "Gate":
                        draw.rectangle((left-3, y-14, left+width+2, y+18), fill="#e2f0eb")
                    draw.text((center, y), f"{v:.1%}", fill=R.INK, font=bold if label == "Gate" else font, anchor="mm")
                    draw.rectangle((left, y+10, left+width-1, y+15), fill="#dfe4e8")
                    filled = round(width*v)
                    if filled:
                        draw.rectangle((left, y+10, left+filled-1, y+15), fill=color)
            result = results[first][fmt]
            drop = f"{result['worst_pp']:.2f}"
            decision = "Yes" if result["pass"] else "No"
            draw.text((805, y), drop if fmt != "Full" else "—", fill=R.INK, font=font, anchor="mm")
            draw.text((900, y), decision if fmt != "Full" else "—", font=bold, anchor="mm",
                      fill=R.INK if result["pass"] else "#a43d10")
    draw.line((20, 662, 940, 662), fill=R.GRID)
    notes = [
        "Extra compares bytes with 32-bit Full. Half uses 16-bit floats. Old stores weights and Diff stores changes at 4 or 8 bits.",
        "Raw uses the earlier model alone. Gate chooses it or the current model using eight observed frames.",
        "Used current is the share of starts assigned to the current model. All bars run from 0 to 100%.",
        "Scores average the two seeds and four recordings. Max drop is the largest shortfall against Full in percentage points.",
        "The gate passes an order if the drop is at most three points on each recording and seed in both worlds."
    ]
    for i, note in enumerate(notes):
        draw.text((20, 676+23*i), note, font=font, fill=R.MUTED_INK)
    R.fit(im, str(path.absolute()))


def selections(out, previous, gates, first, domain, marks, indices):
    """Validate the common model and historic errors before reading any forecasts."""
    def work(fmt):
        records = P.records(out, previous, gates, first, fmt, SEED, domain, marks)
        return next(row for row in records if row[2][1]["exam"] == RECORDING)

    _, _, original, frozen, current = work("Full")
    use, errors = T.choice(*original)
    choices, sources = {"Full": use[indices]}, {"Full": frozen, "Current": current}
    for fmt in P.FORMATS:
        choice, forecast, *references = work(fmt)
        if references != [original, frozen, current]:
            raise ValueError(f"Different gate reference for {fmt}")
        use, _ = T.choice(*choice, errors)
        choices[fmt], sources[fmt] = use[indices], forecast
    return choices, sources


@torch.inference_mode()
def replay(model, exam, indices, record):
    """Match rollout length, warmup and batch size to the CPU scorer, including the decoder."""
    path, meta = record
    saved = gate_eval.read(path, meta)
    np.testing.assert_array_equal(saved["ticks"], E.TICKS, err_msg=str(path))
    copies, starts = exam.regular()
    np.testing.assert_array_equal(saved["e"], copies, err_msg=str(path))
    np.testing.assert_array_equal(saved["s"], starts, err_msg=str(path))
    offsets = np.asarray(E.TICKS)
    batch = meta["batch"]
    groups = indices // batch
    result = np.empty((len(indices), HORIZON, exam.S, exam.S), np.uint8)
    for group in np.unique(groups):
        begin = group*batch
        rows = slice(begin, begin+batch)
        frames, _ = W.dreams(model, exam, copies[rows], starts[rows], E.TICKS[-1], warm=64)
        take = groups == group
        idx = indices[take]
        images = frames[idx-begin]
        truth = exam.frames[copies[idx, None], starts[idx, None]+offsets]
        np.testing.assert_array_equal(W.sq(images[:, offsets-1], truth), saved["sq"][idx], err_msg=str(path))
        result[take] = images[:, :HORIZON]
    return result


def orders(domain):
    """Put the task being restored first, even when the displayed world changes."""
    return sorted(A.ORDERS, key=lambda first: first.lower() != domain)


def predictions(out, previous, gates, domain, exam, marks):
    if exam.seed != E.EXAMS[RECORDING] or E.fingerprint(exam) != marks[domain][RECORDING]:
        raise ValueError("Unexpected movie recording")
    e, s, captions = scenes(exam)
    index = {key: j for j, key in enumerate(zip(*exam.regular(), strict=True))}
    indices = np.array([index[key] for key in zip(e, s, strict=True)])
    forecasts, selected = {}, {}
    for first in orders(domain):
        P.sources(previous, first, SEED, P.STEP)
        use, sources = selections(out, previous, gates, first, domain, marks, indices)
        current = np.stack(list(use.values())).any(0)
        live = np.empty((len(e), HORIZON, exam.S, exam.S), np.uint8)
        if current.any():
            model = A.adapter(previous, first, "Ordinary", SEED, P.STEP)
            try:
                live[current] = replay(model, exam, indices[current], sources["Current"])
            finally:
                model.close()
        for fmt in T.FORMATS:
            key = first, fmt
            selected[key] = use[fmt]
            clips = np.empty_like(live)
            clips[use[fmt]] = live[use[fmt]]
            earlier = ~use[fmt]
            if earlier.any():
                model = P.adapter(out, previous, first, fmt, SEED)
                try:
                    clips[earlier] = replay(model, exam, indices[earlier], sources[fmt])
                finally:
                    model.close()
            forecasts[key] = clips
    return e, s, captions, forecasts, selected


def strips(width, side, domain, selected, i, phase):
    im = Image.new("RGB", (width, STRIP*2), V.BG)
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype(BOLD, 14)
    for j, first in enumerate(orders(domain)):
        old, new = C.domains(first)
        task = "Original" if j == 0 else "New"
        y = STRIP*j + STRIP//2
        draw.text((V.PAD, y), f"{C.NAMES[old]} to {C.NAMES[new]}  /  {task}", font=font, fill=V.INK, anchor="lm")
        for col, fmt in enumerate(T.FORMATS, 1):
            if phase:
                text, color = phase, V.MUTED
            elif selected[first, fmt][i]:
                text, color = "Using current", (118, 194, 255)
            else:
                text, color = f"Using {fmt}", (219, 175, 253)
            draw.text((V.PAD+col*(side+V.GAP), y), text, font=font, fill=color, anchor="lm")
    return np.split(np.asarray(im), 2)


def movie(exam, domain, e, s, captions, forecasts, selected):
    side = exam.S*SCALE
    y1 = V.PAD + 2*V.HEAD + V.CAPTION
    y2 = y1 + side + V.GAP
    phases = {0: "Watching context", G.CONTEXT: "Checking 8 frames", WATCH: None}
    for i, (copy, start, caption) in enumerate(zip(e, s, captions, strict=True)):
        title = (f"{C.NAMES[domain]}    /    {caption}    /    Recording {exam.seed}, copy {copy}, tick {start}"
                 f"    /    Training seed {SEED} at 20k new ticks    /    Purple uses the earlier model. Blue uses the current model.")
        columns = [(f"{fmt} gate", np.stack([forecasts[first, fmt][i] for first in orders(domain)])) for fmt in T.FORMATS]
        frames = V.frames(exam, [copy]*2, [start]*2, columns, real=WATCH, scale=SCALE, title=title, hold=HOLD)
        for k, frame in enumerate(frames):
            if k in phases:
                upper, lower = strips(frame.shape[1], side, domain, selected, i, phases[k])
            yield np.concatenate((frame[:y1], upper, frame[y1:y2], lower, frame[y2:]))


def both_worlds(out, previous, mixed, gates):
    marks = A.marks(mixed)
    for d in ("court", "discs"):
        exam = E.exam_for(A.env(d), RECORDING)
        yield from movie(exam, d, *predictions(out, previous, gates, d, exam, marks))


def render(out, previous, mixed, gates, images, charts_only=False):
    with np.load(out / "worlds.npz") as data:
        chart(*series(data), images / "compressed.png")
    if not charts_only:
        path = out / "videos" / "compressed.mp4"
        temp = path.with_suffix(".tmp.mp4")
        count = V.write_mp4(str(temp), both_worlds(out, previous, mixed, gates), fps=FPS)
        if count != 8*(WATCH+2*HOLD+HORIZON):
            raise ValueError(f"Unexpected movie length of {count} frames")
        temp.replace(path)
        print(path, count, "frames", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--previous", type=Path, default=E.DATA / "exp_00190")
    p.add_argument("--mixed", type=Path, default=E.DATA / "exp_00170")
    p.add_argument("--gates", type=Path, default=E.DATA / "exp_00192")
    p.add_argument("--images", type=Path)
    p.add_argument("--charts-only", action="store_true")
    args = p.parse_args()
    render(args.out, args.previous, args.mixed, args.gates, args.images or args.out / "images", args.charts_only)
