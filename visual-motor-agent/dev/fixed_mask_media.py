"""Tasks 00211, 00213 and 00214. Compare two training phases on vm-00193's fixed examples.

Run once per experiment after its summary. Use --other for the Alternating
archive in Split and the Split archive in Routed. With --charts-only only
the local worlds.npz is needed.
"""
import argparse
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import cadence_media as C
from clip_media import BOLD
import fixed_mask_eval as A
import readme_images as R
import wm_video as V
import worlds_eval as E


CASES = {"Split": ("Ordinary", "Split", "Alternating"), "Alternating": ("Ordinary", "Alternating"),
         "Routed": ("Ordinary", "Routed", "Split")}
TITLES = {"Split": "One fixed half of the weights per world",
          "Alternating": "Alternating the trainable half at every update",
          "Routed": "Using the same half of the weights for learning and prediction"}
LABELS = {"Ordinary": "All weights update", "Split": "One fixed half per world",
          "Alternating": "Switch halves every update"}
STARTS = {"court": ((0, 950), (0, 450), (1, 200), (4, 1325)),
          "discs": ((0, 200), (0, 325), (1, 450), (1, 200))}
SCALE = 6


def series(data, arm):
    """Average the four recordings equally. Keep each cycle, seed and last world."""
    np.testing.assert_array_equal(data["ticks"], A.TICKS)
    np.testing.assert_array_equal(data["cycles"], A.CYCLES)
    scores = {}
    for case in CASES[arm]:
        for last in C.WORLDS:
            for d in C.WORLDS:
                key = f"{case}_Live_{last}_{d}_{E.KINDS[d][0]}"
                values = data[key]
                if (values.shape != (len(E.EXAMS), 2, len(A.CYCLES), len(A.TICKS))
                        or not ((0 <= values) & (values <= 1)).all()):
                    raise ValueError(f"Invalid position scores for {key}")
                scores[case, last, d] = values[..., A.TICKS.index(C.PRIMARY)].mean(0)
    return scores


def chart(scores, arm, path):
    cases = CASES[arm]
    stride = 36*len(cases)+40
    bottom = 192+4*stride
    im, draw = C.canvas(TITLES[arm], "four recordings at each checkpoint", bottom+115)
    cols = []
    font = V.font(15)
    bold = ImageFont.truetype(BOLD, 14)
    for j, d in enumerate(C.WORLDS):
        for r, (last, world) in enumerate(C.WORLDS.items()):
            mid = 231+410*j+198*r
            draw.text((mid, 148), f"{world} last", font=bold, anchor="mm", fill=R.INK)
            for i in range(2):
                x = mid-47+i*94
                cols.append((d, last, i, x))
                draw.text((x, 171), f"Seed {i+1}", font=V.font(14), anchor="mm", fill=R.MUTED_INK)
    for group, end in enumerate((None, *A.CYCLES)):
        top = 192+stride*group
        if end is None:
            C.band(draw, top, "Mean", "Three cycles with equal weight")
        else:
            C.band(draw, top, f"{end//1000}k pair", f"Checkpoints at {end-2000:,} and {end:,} ticks")
        for row, case in enumerate(cases):
            y = top+45+36*row
            draw.text((28, y), case, font=font, anchor="lm", fill=R.INK)
            for d, last, seed, x in cols:
                a = scores[case, last, d][seed]
                value = a.mean() if end is None else a[group-1]
                C.cell(draw, x, y, value, 84, d == last, font)
    if arm == "Routed":
        notes = ["Ordinary updates all weights. Routed and Split update half A in Breakout and half B in Discs.",
                 "Routed uses the known world to predict with that half alone. Split and Ordinary predict with both halves."]
    else:
        notes = ["Ordinary updates all weights. Alternating switches halves on every update in both worlds."]
        if arm == "Split":
            notes.append("Split updates half A in Breakout and half B in Discs. Both halves contribute to every forecast.")
        else:
            notes.append("Each half learns from both worlds. Every forecast uses all weights.")
    notes += ["Training switches worlds every 2,000 ticks. Seed 1 starts in Breakout and seed 2 in Discs.",
              "The first checkpoint in each pair has one extra block on the last world. The second has equal exposure."]
    C.footer(im, draw, bottom, notes, path)


def predictions(roots, domain, exam, marks):
    """Replay the exact CPU batches used for each arm's published scores."""
    if exam.seed != E.EXAMS[C.RECORDING] or E.fingerprint(exam) != marks[domain][C.RECORDING]:
        raise ValueError("Unexpected movie recording")
    e, s, captions = C.scenes(exam)
    if tuple(zip(e, s, strict=True)) != STARTS[domain]:
        raise ValueError("Movie starts differ from vm-00193")
    forecasts = {}
    cycle = A.CYCLES[-1]
    for case, root in roots.items():
        pair = []
        for last in C.WORLDS:
            step = A.step_at(C.SEED, cycle, last)
            records = A.records(root, case, C.SEED, cycle, last, domain, marks)
            path, meta = next((p, m) for p, m in records if m["exam"] == C.RECORDING)
            with closing(A.adapter(root, case, C.SEED, step, domain=domain)) as model:
                pair.append(C.replay(model, exam, e, s, path, meta))
        forecasts[case] = np.stack(pair)
    return e, s, captions, forecasts


def strips(width, domain):
    im = Image.new("RGB", (width, 2*C.STRIP), V.BG)
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype(BOLD, 14)
    for j, (last, world) in enumerate(C.WORLDS.items()):
        step = A.step_at(C.SEED, A.CYCLES[-1], last)
        y = j*C.STRIP+C.STRIP//2
        draw.text((V.PAD, y), f"Last block on {world}    /    {step:,} training ticks",
                  anchor="lm", font=font, fill=V.INK)
        same = last == domain
        draw.text((width-V.PAD, y), "Recent skill" if same else "Retention after the switch",
                  anchor="rm", font=font, fill=V.REAL if same else V.DREAM)
    return np.split(np.asarray(im), 2)


def movie(exam, domain, e, s, captions, forecasts):
    y1 = V.PAD+2*V.HEAD+V.CAPTION
    y2 = y1+exam.S*SCALE+V.GAP
    key = "Yellow outlines the ball" if domain == "court" else "Green outlines food, red outlines poison"
    labels = LABELS
    if "Routed" in forecasts:
        half = {"court": "A", "discs": "B"}[domain]
        labels = {"Ordinary": "Updates and predicts with all weights",
                  "Routed": f"Updates and predicts with half {half} only",
                  "Split": f"Updates half {half}, predicts with both halves"}
    for i, (copy, start, caption) in enumerate(zip(e, s, captions, strict=True)):
        title = (f"{C.WORLDS[domain]}    /    {caption}    /    Recording {exam.seed}, copy {copy}, tick {start}"
                 f"    /    Training seed {C.SEED}    /    {key}")
        columns = [(f"{case} · {labels[case]}", pair[:, i]) for case, pair in forecasts.items()]
        frames = V.frames(exam, [copy]*2, [start]*2, columns, real=C.HISTORY, scale=SCALE, title=title, hold=C.HOLD)
        for k, frame in enumerate(frames):
            if k == 0:
                upper, lower = strips(frame.shape[1], domain)
            display = np.concatenate((frame[:y1], upper, frame[y1:y2], lower, frame[y2:]))
            yield display
            if k == C.HISTORY+C.HOLD+C.PRIMARY-1:
                for _ in range(C.PAUSE):
                    yield display


def both_worlds(roots, marks):
    for d in C.WORLDS:
        exam = E.exam_for(A.env(d), C.RECORDING)
        yield from movie(exam, d, *predictions(roots, d, exam, marks))


def render(out, arm, mixed, ordinary, images, other=None, charts_only=False):
    other_case = CASES[arm][2] if len(CASES[arm]) == 3 else None
    if other_case and not charts_only and other is None:
        raise ValueError(f"The {arm} movie needs --other pointing to the {other_case} archive")
    with np.load(out / "worlds.npz") as data:
        scores = series(data, arm)
    chart(scores, arm, images / "masks.png")
    if not charts_only:
        roots = {"Ordinary": ordinary, arm: out}
        if other_case:
            roots[other_case] = other
        path = out / "videos" / "masks.mp4"
        temp = path.with_suffix(".tmp.mp4")
        count = V.write_mp4(str(temp), both_worlds(roots, A.marks(mixed)), fps=C.FPS)
        if count != 8*(C.HISTORY+2*C.HOLD+A.TICKS[-1]+C.PAUSE):
            raise ValueError(f"Unexpected movie length of {count} frames")
        temp.replace(path)
        print(path, count, "frames", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arm", choices=CASES, required=True)
    p.add_argument("--mixed", type=Path, default=E.DATA / "exp_00170")
    p.add_argument("--ordinary", type=Path, default=E.DATA / "exp_00193")
    p.add_argument("--images", type=Path)
    p.add_argument("--other", type=Path, help="Alternating archive for Split, Split archive for Routed")
    p.add_argument("--charts-only", action="store_true")
    args = p.parse_args()
    render(args.out, args.arm, args.mixed, args.ordinary, args.images or args.out / "images",
           args.other, args.charts_only)
