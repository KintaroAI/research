"""Task 00222. Display the two chosen expert IDs at the last observed grid."""
import argparse
from pathlib import Path

from PIL import ImageDraw
import numpy as np

from composite_media import W, examples, PERM, RECORDING, R, V, bold, tile, heading


def render(out, images):
    images.mkdir(parents=True, exist_ok=True)
    sample = examples(W.exam(RECORDING, PERM))[0]
    paths = []
    for arm in ("Fixed", "Learned"):
        with np.load(out / f"{arm}_s1" / "forecast_60000.npz") as raw:
            paths.append(raw["paths"])
    im, d = heading("Which experts receive each patch?",
                    "Seed 1    /    60k ticks    /    Same three paths and positions, with the two brighter shades exchanged", 942)
    side, step = 240, 60
    xs = (100, 410, 704)
    for left, text in zip(xs, ("Last observation", "Fixed router", "Learned router")):
        d.text((left+side//2, 93), text, font=bold(16), fill=R.INK, anchor="mm")
    colors = ("#007365", "#A14B12")
    for row, perm in enumerate((0, PERM)):
        exam = W.exam(RECORDING, perm)
        frame = exam.frames[sample.copy, sample.tick]
        xy = exam.xy[sample.copy, sample.tick]
        y = 118 + row*258
        d.text((15, y+105), ("Original", "Unseen")[row], font=bold(14), fill=R.INK)
        d.text((15, y+129), f"Set {perm}", font=V.font(13), fill=R.MUTED_INK)
        panel = tile(frame, side)
        grid = ImageDraw.Draw(panel)
        for p in range(step, side, step):
            grid.line((p, 0, p, side-1), fill="#596269")
            grid.line((0, p, side-1, p), fill="#596269")
        im.paste(panel, (xs[0], y))
        for i in range(16):
            col, r = i%4, i//4
            occupied = ((xy//16 == (col, r)).all(1)).any()
            if occupied:
                x0, y0 = xs[0]+step*col, y+step*r
                d.rectangle((x0, y0, x0+step-1, y0+step-1), outline="#efd163", width=2)
            for j, data in enumerate(paths):
                a, b = sorted(data[0, perm, sample.index, 5, i].tolist())
                x0, y0 = xs[j+1]+step*col, y+step*r
                d.rectangle((x0, y0, x0+step-2, y0+step-2),
                            fill=("#d3f2e8", "#fde8d6")[j] if occupied else "#e9eef1")
                d.text((x0+29, y0+29), f"{a}·{b}", anchor="mm",
                       fill=colors[j] if occupied else "#425263", font=bold(15) if occupied else V.font(15))
    d.text((18, 637), "Each cell lists the two selected experts in numerical order. Highlighted cells contain a square’s center.",
           font=V.font(15), fill=R.INK)
    d.text((18, 664), f"Recording {RECORDING}, copy {sample.copy}, tick {sample.tick}. The model receives no object coordinates.",
           font=V.font(14), fill=R.MUTED_INK)
    d.text((18, 716), "Share of expert selections at the last observed grid", font=bold(17), fill=R.INK)
    d.text((18, 749), "All 3,072 starts, including background tiles. A perfectly even distribution would give each expert 5%.",
           font=V.font(14), fill=R.MUTED_INK)
    for j, data in enumerate(paths):
        y = 788+j*60
        d.text((18, y+17), ("Fixed", "Learned")[j], anchor="lm", fill=colors[j], font=bold(15))
        hist = np.bincount(data[:, :, :, 5].ravel(), minlength=20)
        for k, value in enumerate(hist/hist.sum()):
            x = 123+41*k
            d.rectangle((x, y, x+37, y+36), fill="#e6ebee")
            if value > 0:
                d.rectangle((x, y+36-int(round(value*72)), x+37, y+36), fill=colors[j])
            d.text((x+19, y+19), f"{100*value:.1f}", anchor="mm",
                   font=bold(11), fill="white" if value>.15 else R.INK,
                   stroke_width=1, stroke_fill=colors[j] if value>.15 else "#e6ebee")
            if j == 1:
                d.text((x+19, y+55), str(k), font=V.font(12), fill=R.MUTED_INK, anchor="mm")
    d.text((18, 903), "Expert ID", font=V.font(13), anchor="lm", fill=R.MUTED_INK)
    R.fit(im, str(images / "routes.png"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    render(**vars(parser.parse_args()))
