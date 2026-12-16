"""Task 00182. Show the first early turn and its paired history after a gap.

After memory_probe.py has saved the 120k probes, run on the same CPU:
    ./venv/bin/python memory_media.py --out DIR --single SINGLE --images DIR/images --gaps 32 64
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from clip_media import BOLD, examples
from forecast_media import heading
import latent_wm as L
import memory_probe as P
import memory_wm as M
import readme_images as R
import wm_video as V


EXAM = "spare3001"
STEP = 120000


def pair(exam):
    """Select before inference, using the same early turn as the ordinary forecast."""
    e, s = exam.regular()
    copy, tick = (a[1] for a in examples(exam))
    first, = np.flatnonzero((e == copy) & (s == tick))
    idx = np.array([first, P.partners(e, s)[first]])
    np.testing.assert_array_equal([e[idx], s[idx]], [[0, 8], [1075, 1075]])
    x = exam.frames[e[idx, None], s[idx, None] + np.arange(-63, 1)]
    # Keep the CPU probe's batch shape and rounding, using only these two histories.
    return idx, torch.from_numpy(x).repeat(P.BATCH // 2, 1, 1, 1)


def verified(model, arm, obs, idx, record, truth, gaps):
    """Replay the existing probe and require agreement before drawing any panels."""
    partner = np.arange(len(obs)) ^ 1
    outputs, checks = P.predict(model, obs, partner, arm, True)
    for gap in gaps:
        h = P.INTERVENTIONS.index(gap)
        if arm == "Single":
            # The baseline has pixel sums for both futures but no recurrent clip hashes.
            image = outputs[""][gap][:2]
            for key, target in (("sq", truth[gap]), ("other_sq", truth[gap][::-1])):
                np.testing.assert_array_equal(P.W.sq(image, target), record[key][idx, P.GAPS.index(gap)])
        else:
            for key in ("clip_hash", "swap_clip_hash", "reset_clip_hash"):
                np.testing.assert_array_equal(checks[key][:2, h], record[key][idx, h], err_msg=f"{arm} {key}")
    return {(prefix, gap): values[gap][:2] for prefix, values in outputs.items() for gap in gaps}


def forecasts(out, single, exam, gaps):
    idx, obs = pair(exam)
    e, s = exam.regular()
    mark = P.fingerprint(exam)
    truth = {g: exam.frames[e[idx], s[idx] + g + 8] for g in gaps}
    predictions = {}
    for seed in (1, 2):
        for arm in P.ARMS:
            name = f"{arm}_s{seed}"
            base = out / "probe" / EXAM / f"{name}_{STEP}"
            meta = dict(life=name, step=STEP, exam=EXAM, seed=exam.seed, frames=mark, training_seed=seed,
                        starts=len(e), batch=P.BATCH, gaps=list(P.GAPS))
            if not P.complete(base, meta):
                raise ValueError(f"Missing or damaged probe at {base}")
            run = (single if arm == "Single" else out) / name
            load = L.load if arm == "Single" else M.load
            model = load(run / f"ckpt_{STEP:08d}.pt", device="cpu")
            if model.cfg.get("memory", "single") != arm.lower():
                raise ValueError(f"Expected {arm} in {run}")
            with np.load(base.with_suffix(".npz")) as record:
                np.testing.assert_array_equal(record["e"], e)
                np.testing.assert_array_equal(record["s"], s)
                np.testing.assert_array_equal(record["partner"][idx], idx[::-1])
                np.testing.assert_array_equal(record["gaps"], P.GAPS)
                predictions[seed, arm] = verified(model, arm, obs, idx, record, truth, gaps)
    return e[idx], s[idx], predictions


def panel(exam, copies, starts, preds, gap, path):
    tick = gap + 8
    im, draw = heading(f"Two scenes after {gap} missing frames",
                       f"Exam 3001    /    Last seen at tick {starts[0]}    /    Forecast at +{tick}    /    120k training ticks",
                       650)
    side = 100
    xs = (84, 190, 306, 412, 518, 624, 740, 846)
    bold = ImageFont.truetype(BOLD, 14)
    for first, last, title, color in ((0, 1, "World", R.INK), (2, 5, "Carry", "#006c62"),
                                      (6, 7, "Other models", "#2066a5")):
        left, right = xs[first], xs[last] + side
        draw.text(((left + right) // 2, 84), title, fill=color, anchor="mm", font=bold)
        draw.line((left, 99, right - 1, 99), fill=color, width=2)
    labels = ("Last seen", f"Real +{tick}", "Original", "With rims", "Swap", "Reset", "Recent", "Single")
    for x, label in zip(xs, labels):
        draw.text((x + side // 2, 116), label, fill=R.INK, anchor="mm", font=V.font(14))
    for seed in (1, 2):
        carry = preds[seed, "Carry"]
        for i, (copy, t) in enumerate(zip(copies, starts)):
            y = 133 + 225 * (seed - 1) + 106 * i
            draw.text((14, y + 39), f"Seed {seed}", fill=R.INK, anchor="lm", font=bold)
            draw.text((14, y + 60), f"Copy {copy}", fill=R.MUTED_INK, anchor="lm", font=V.font(13))
            frames = (exam.frames[copy, t], exam.frames[copy, t + tick], carry["", gap][i], carry["", gap][i],
                      carry["swap_", gap][i], carry["reset_", gap][i],
                      preds[seed, "Recent"]["", gap][i], preds[seed, "Single"]["", gap][i])
            for col, (x, frame) in enumerate(zip(xs, frames, strict=True)):
                tile = Image.fromarray(frame).resize((side, side), Image.Resampling.NEAREST).convert("RGB")
                if col == 3:
                    V.outlines(ImageDraw.Draw(tile), exam, copy, t + tick, 0, 0, side / exam.S)
                im.paste(tile, (x, y))
    for y, text in ((587, "Rims show the true food (green) and poison (red) positions on a copy of the Carry forecast."),
                    (612, "Swap exchanges the states within each seed. Reset clears them. Single predicts through the gap.")):
        draw.text((16, y), text, fill=R.MUTED_INK, font=V.font(15))
    R.fit(im, str(path))


def render(out, single, images, gaps):
    env = json.loads((out / "Carry_s1/info.json").read_text())["config"]["env"]
    exam = P.exam_for(env, EXAM)
    copies, starts, preds = forecasts(out, single, exam, gaps)
    for gap in gaps:
        path = images / f"gap{gap}.png"
        panel(exam, copies, starts, preds, gap, path)
        print(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--single", type=Path, default=P.DATA / "exp_00165")
    p.add_argument("--images", type=Path)
    p.add_argument("--gaps", type=int, nargs="+", choices=P.INTERVENTIONS, default=[32])
    args = p.parse_args()
    render(args.out, args.single, args.images or args.out / "images", args.gaps)
