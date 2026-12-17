"""Post hoc check of the 40k Quad seed 2 long forecast in vm-00181.

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 ./venv/bin/python -Bu rollout_early.py --out ~/data/research/visual-motor-agent/exp_00181

The two exits use the same CPU checkpoint. Add --check to recount from the
saved frames under early/ without running the network. An optional --figure
PATH renders one matched example after this verification.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import rollout_sanity as S


STEP = 40000
SEED = 2
ARMS = ("QuadFirst", "Quad")


def coverage(images, threshold):
    """Fraction of pixels brighter than the midpoint of background and food."""
    return (images > threshold).mean(axis=(0, 2, 3))


def extra(scores, args, root, arm, name, exam):
    """Compare foreground coverage to the original reader's positive detections."""
    stem = Path("discs") / name / f"{arm}_s{SEED}_{STEP}.npz"
    threshold = (exam.cfg.bg + exam.cfg.grey) / 2
    with np.load(args.out / "sanity" / stem) as f:
        truth = exam.frames[f["e"][:, None], f["s"][:, None] + f["ticks"]]
        forecast, real = coverage(f["images"], threshold), coverage(truth, threshold)
    with np.load(root / "exams" / name / stem.name) as f:
        found = f["found"][f["kinds"] == "food"].mean(axis=(0, 1))[S.COLUMNS]
    for i, score in enumerate(scores):
        score.update(coverage=float(forecast[i]), true_coverage=float(real[i]), found=float(found[i]))


def summary(rows):
    md = S.summary(rows, STEP).replace("# Endpoint checks", "# Post hoc check of two exits on the same weights")
    lines = [md, "## Bright area and food detections", "",
             "Bright counts all pixels above 57.5, halfway from background to food. "
             "Found counts food targets with a positive reader response anywhere within its search radius. "
             "The hit score above also requires a location within two pixels.", "",
             "| Exit | Tick | Bright % | True bright % | Found % |",
             "|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        for tick in S.TICKS:
            group = [r for r in rows if r["arm"] == arm and r["tick"] == tick]
            values = [100 * np.mean([r[k] for r in group]) for k in ("coverage", "true_coverage", "found")]
            lines.append(f"| {arm} | +{tick} | " + " | ".join(f"{x:.3f}" for x in values) + " |")
    return "\n".join(lines) + "\n"


def figure(dest, exam, path):
    """Show the eighth regular start from copy zero of the verified 3001 replay."""
    from PIL import Image, ImageFont
    import forecast_media as M
    import readme_images as R

    start = 1075
    columns = [exam.frames[0, start + np.array(S.TICKS)]]
    for arm in ARMS:
        base = dest / "sanity/discs/spare3001" / f"{arm}_s{SEED}_{STEP}.npz"
        with np.load(base) as f:
            np.testing.assert_array_equal(f["ticks"], S.TICKS)
            np.testing.assert_array_equal((f["e"][7], f["s"][7]), (0, start))
            columns.append(f["images"][7])
    im, draw = M.heading("One pass and four passes from the same checkpoint",
                         f"Discs    /    Seed {SEED} at {STEP:,} training ticks    /    Exam 3001    /    "
                         f"Copy 0, last observation at tick {start:,}", 664)
    font = ImageFont.truetype(M.BOLD, 18)
    draw.text((72, 89), "Ticks ahead", fill=R.MUTED_INK, anchor="mm", font=M.V.font(16))
    for i, tick in enumerate(S.TICKS):
        draw.text((72, 244 + 272*i), f"+{tick}", fill=R.INK, anchor="mm", font=font)
    labels = ("True future", "QuadFirst · One pass", "Quad · Four passes")
    for j, (frames, label) in enumerate(zip(columns, labels, strict=True)):
        x = 140 + 272*j
        draw.text((x+128, 89), label, fill=R.INK, font=font, anchor="mm")
        for i, frame in enumerate(frames):
            tile = Image.fromarray(frame).resize((256, 256), Image.Resampling.NEAREST)
            im.paste(tile, (x, 116 + 272*i))
    R.fit(im, str(path.absolute()))


def main(out, check=False, image=None):
    if image is not None and (not check or image.suffix.lower() != ".png"):
        raise ValueError("Use --figure PATH.png with --check")
    root, dest = out / "discs", out / "early"
    args = argparse.Namespace(step=STEP, out=dest, check=check)
    run = root / f"Quad_s{SEED}"
    info = json.loads((run / "info.json").read_text())
    if info["seed"] != SEED or info["config"]["online"]["steps"] != 240000:
        raise ValueError(f"Wrong training run at {run}")
    exams = {name: S.E.exam_for(info["config"]["env"], name) for name in S.E.EXAMS}
    rows = []
    for arm in ARMS:
        source, module, passes, cfg = S.R.settings(arm)
        np.testing.assert_equal(source, "Quad")
        np.testing.assert_equal(info["config"]["model"], cfg)
        adapter = None if check else S.F.load_adapter(run, STEP, module, passes, device="cpu")
        try:
            if adapter is not None:
                np.testing.assert_equal(adapter.model.cfg, cfg)
            for name, exam in exams.items():
                scores = S.record(args, "discs", root, arm, SEED, name, exam, adapter)
                extra(scores, args, root, arm, name, exam)
                rows.extend(scores)
        finally:
            if adapter is not None:
                adapter.close()
    results = dict(step=STEP, experiment=181, rows=rows)
    markdown = summary(rows)
    if check:
        np.testing.assert_equal(json.loads((dest / "results.json").read_text()), results)
        np.testing.assert_equal((dest / "summary.md").read_text(), markdown)
        print("Recounted", len(rows), "early rows")
        if image is not None:
            figure(dest, exams["spare3001"], image)
            print(image)
    else:
        (dest / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        (dest / "summary.md").write_text(markdown)
        print(dest / "summary.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Root of exp_00181")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--figure", type=Path, help="With --check, save the verified 3001 example as a PNG")
    options = parser.parse_args()
    main(options.out, options.check, options.figure)
