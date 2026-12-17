"""Task 00203. Draw the three saved candidates for a fixed start in each world.

    ./venv/bin/python -B futures_display.py --out /path/to/exp_00189

The two real frames come from the same fingerprint-checked recordings as the
scores. Predictions and branch weights come only from the saved +8 records.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFont

import forecast_media as M
import futures_eval as E
import readme_images as R


EXAM, COPY, START = "spare3001", 0, 700
SEED, STEP, TICK = 1, 60000, 8
WORLDS = (("discs", "Discs"), ("court", "Breakout"))


def read(out, world, arm, exam):
    """Check identity, checksum and start order before selecting a single row."""
    e, s = exam.regular()
    life = f"{arm}_s{SEED}"
    base = out / world / "futures" / EXAM / f"{life}_{STEP}"
    meta = json.loads(base.with_suffix(".json").read_text())
    payload = base.with_suffix(".npz").read_bytes()
    expected = dict(life=life, step=STEP, world=world, exam=EXAM, frames=E.FRAMES[world][EXAM],
                    seed=exam.seed, starts=len(e), tick=TICK, sha256=hashlib.sha256(payload).hexdigest())
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Wrong or damaged candidate record at {base}")
    with np.load(io.BytesIO(payload)) as a:
        np.testing.assert_array_equal((a["e"], a["s"]), (e, s), err_msg=str(base))
        i, = np.flatnonzero((e == COPY) & (s == START))
        images = a["images"][i]
        x = a["logits"][i].astype(np.float64)
    if images.shape != (3, 64, 64) or images.dtype != np.uint8 or x.shape != (3,) or not np.isfinite(x).all():
        raise ValueError(f"Expected three byte images and three finite logits at {base}")
    p = np.exp(x - x.max())
    return images, p / p.sum()


def render(out):
    im, draw = M.heading("Three forecasts of the frame eight ticks ahead",
                         f"Exam {E.EXAMS[EXAM]}, copy {COPY}, last observation at tick {START}"
                         f"    /    Training seed {SEED}    /    {STEP:,} training ticks", 474)
    bold = ImageFont.truetype(M.BOLD, 16)
    regular = M.V.font(16)
    for x, label in zip((76, 348, 752), ("True frame", *E.ARMS), strict=True):
        draw.text((x, 88), label, font=bold, fill=R.INK, anchor="mm")

    def tile(frame, x, y):
        im.paste(Image.fromarray(frame).resize((128, 128), Image.Resampling.NEAREST), (x, y))

    for j, (world, label) in enumerate(WORLDS):
        exam = E.recording(world, EXAM)
        y = 106 + 170*j
        tile(exam.frames[COPY, START + TICK], 12, y)
        draw.text((76, y+146), label, font=bold, fill=R.INK, anchor="mm")
        for a, arm in enumerate(E.ARMS):
            images, p = read(out, world, arm, exam)
            for k, frame in enumerate(images):
                x = 152 + 404*a + 132*k
                tile(frame, x, y)
                chosen = k == p.argmax()
                if chosen:
                    draw.rounded_rectangle((x+17, y+133, x+111, y+160), radius=5, fill="#006e73")
                draw.text((x+64, y+146), f"{p[k]:.2%}", font=bold if chosen else regular,
                          fill="white" if chosen else R.INK, anchor="mm")
    draw.text((12, 447), "Probabilities follow the model’s candidate order. Teal marks the most likely forecast.",
              font=M.V.font(15), fill=R.MUTED_INK)
    dest = out / "images" / "candidates.png"
    R.fit(im, str(dest))
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(render(parser.parse_args().out))
