"""Draw the paired score sheets and exam 3001 movies for vm-00186 and vm-00187."""
from pathlib import Path

import numpy as np
from PIL import ImageFont

from clip_media import BOLD
from forecast_media import heading
import readme_images as R
import rehearsal_eval as A
import rehearsal as T
import wm_measures as W
import worlds_eval as E
import wm_video as V
from worlds_media import scenes


NAMES = {"court": "Breakout", "discs": "Discs"}


def series(first, domain):
    """Only the original world has a pre-switch baseline."""
    if first is None:
        return {"Mixed": "Mixed", "Shared": "Shared", "Mask": "Mask"}
    rows = {first: "Before"} if first.lower() == domain else {}
    rows.update({first + str(rate): f"{rate}% replay" for rate in T.RATES})
    return rows


def chart(data, first, path):
    np.testing.assert_array_equal(data["ticks"], E.TICKS)
    np.testing.assert_array_equal(data["steps"], E.STEPS)
    if first is None:
        title = "Masking in one shared model and in separate models"
        subtitle = "Mixed and Shared alternate worlds. Mask trains separately. Each world supplies 70k to 120k ticks."
        order = E.DOMAINS
    else:
        old = first.lower()
        order = (old, next(d for d in E.DOMAINS if d != old))
        title = f"Replay after switching from {NAMES[old]} to {NAMES[order[1]]}"
        subtitle = "Before uses the 120k weights. Replay rates give the share of replay windows from the first world."
    height = 132 + sum(94 + 64*len(series(first, d)) for d in order)
    im, draw = heading(title, subtitle, height)
    cmap = R.matplotlib.colors.LinearSegmentedColormap.from_list("held", ["#eef3f7", "#88c5dd", "#124777"])
    top = 88
    for d in order:
        rows = series(first, d)
        field = E.KINDS[d][0]
        name = "Ball when fully visible" if d == "court" else "Food discs"
        draw.text((20, top), name, fill=R.INK, font=ImageFont.truetype(BOLD, 17))
        for x, text in ((455, "Mean over six checkpoints"), (839, "Final checkpoint")):
            draw.text((x, top+12), text, anchor="mm", fill=R.INK, font=ImageFont.truetype(BOLD, 14))
        for col, tick in enumerate((*E.TICKS, 16, 32)):
            x = 213 + col*101 + 22*(col >= 5)
            draw.text((x+48, top+39), f"+{tick}", anchor="mm", fill=R.MUTED_INK, font=V.font(14))
            for i, (arm, label) in enumerate(rows.items()):
                values = data[f"{d}_{arm}_{field}"]
                if values.shape != (4, 2, len(A.steps(arm)), 5) or not ((0 <= values) & (values <= 1)).all():
                    raise ValueError(f"Unexpected position scores for {arm} on {d}")
                for j in (0, 1):
                    y = top + 56 + 32*i + (32*len(rows)+9)*j
                    if not col:
                        if not i:
                            draw.text((20, y+14), f"Seed {j+1}", anchor="lm", fill=R.INK,
                                      font=ImageFont.truetype(BOLD, 14))
                        draw.text((104, y+14), label, anchor="lm", fill=R.INK, font=V.font(14))
                    if col >= 5 and arm in T.ORDERS:
                        draw.text((x+48, y+14), "—", anchor="mm", fill=R.MUTED_INK, font=V.font(14))
                        continue
                    measured = values[:, j, :, E.TICKS.index(tick)]
                    value = measured.mean() if col < 5 else measured[:, -1].mean()
                    draw.rectangle((x, y, x+95, y+27), fill=R.matplotlib.colors.to_hex(cmap(value)))
                    draw.text((x+48, y+14), f"{value:.1%}", anchor="mm", font=V.font(14),
                              fill="white" if value > .79 else "#101921")
        top += 94 + 64*len(rows)
    draw.text((20, top-7), "Within two pixels    /    Mean of four open exams    /    Missing predictions count as misses",
              fill=R.MUTED_INK, font=V.font(14))
    R.fit(im, str(path))


def predictions(args, domain, rows, exam, markers):
    e, s, captions = scenes(exam)
    if E.fingerprint(exam) != markers[domain]["spare3001"]:
        raise ValueError("The movie recording differs from the scored one")
    pred = {}
    for arm in rows:
        step = A.steps(arm)[-1]
        for seed in (1, 2):
            path, meta = next((p, m) for p, m in A.records(args.out, domain, arm, seed, step, markers)
                              if m["exam"] == "spare3001")
            if not E.complete(path, meta):
                raise ValueError(f"Missing or damaged endpoint record at {path}")
            run = A.source(args, domain, arm, seed)
            model = A.adapter(run, arm, seed, step, domain)
            try:
                pred[arm, seed] = W.dreams(model, exam, e, s, E.TICKS[-1])[0]
            finally:
                model.close()
    return e, s, captions, pred


def movie(exam, rows, title, e, s, captions, pred):
    for i, (copy, start, caption) in enumerate(zip(e, s, captions, strict=True)):
        heading = f"{title}    /    {caption}    /    Exam 3001, copy {copy}, tick {start}    /    Seed 1 above, seed 2 below"
        columns = [(f"{label} · {A.steps(arm)[-1]//1000}k", np.stack([pred[arm, seed][i] for seed in (1, 2)]))
                   for arm, label in rows.items()]
        yield from V.frames(exam, [copy]*2, [start]*2, columns, real=24, scale=4, title=heading, hold=10)


def render(args):
    images = args.images or args.out / "images"
    markers = A.marks(args.mixed)
    orders = [None] if args.study == "shared" else T.ORDERS
    with np.load(args.out / "worlds.npz") as summary:
        data = dict(summary)
    for first in orders:
        chart(data, first, images / (f"{first.lower()}_first.png" if first else "scores.png"))
    for d in E.DOMAINS:
        exam = E.exam_for(T.worlds()[d], "spare3001")
        for first in orders:
            rows = series(first, d)
            title = (NAMES[first.lower()] + " first" if first else "Shared model") + f"    /    {NAMES[d]}"
            content = predictions(args, d, rows, exam, markers)
            path = args.out / "videos" / ((f"{first.lower()}_first_" if first else "") + d + ".mp4")
            count = V.write_mp4(str(path), movie(exam, rows, title, *content), fps=12)
            print(path, count, "frames")


if __name__ == "__main__":
    parser = A.parser(__doc__)
    parser.add_argument("--images", type=Path)
    render(parser.parse_args())
