"""Task 00290. Compare the old and new shortcuts on the very same observations."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import band_media as B
from folio_media import label
import readme_images as P


POLICIES = B.Policies(("Four", "Two", "Three"), ("Cue off", "2 cues", "3 cues"), (4, 2, 3),
                      "Four waits for four wins. Two and Three switch early only if the strip backs every win in the initial streak.")
ROWS = (*POLICIES.names, "Shuffled")


def examples(old, new):
    """Select the first occurrence of each pattern, including any remaining false alarm."""
    changes = new.data.switches()
    quick = changes[new.shortcut[1, changes+2]]
    result = [B.Case(quick[0], 5, "Three switches early") if len(quick)
              else B.Case(changes[0], 5, "A real change")]
    both = sorted((a, width) for width, ids in enumerate(B.bursts(new.data.noise), 2) for a in ids)
    avoided, residual = [], []
    for a, width in both:
        if new.shortcut[1, a:a+width].any():
            residual.append(B.Case(a, width+5, "Three also switches away"))
        elif old.shortcut[1, a:a+width].any():
            avoided.append(B.Case(a, width+5, "Three avoids a false alarm"))
    result.extend([*avoided[:1], *residual[:1]])
    for a, width in both:
        if len(result) == 3:
            break
        if all(a != event.first for event in result):
            result.append(B.Case(a, width+5, "Misleading feedback"))
    return result


def matched(old, new, events):
    """Preview indices may differ when a new policy changes paths at other times."""
    for x, y in ((old.duration, new.duration), (old.band, new.band),
                 (old.data.actual, new.data.actual), (old.data.noise, new.data.noise)):
        if not np.array_equal(x, y):
            raise ValueError("Different stream or cue pixels")
    ids = np.unique(np.concatenate([np.arange(e.first, e.first+e.count) for e in events]))

    def offsets(d):
        idx = np.searchsorted(d.index, ids)
        if np.any(idx >= len(d.index)) or not np.array_equal(d.index[idx], ids):
            raise ValueError("Unmatched example")
        return idx

    a, b = offsets(old.data), offsets(new.data)

    def stack(x, y, preview=False):
        if preview:
            x, y = x[:, a], y[:, b]
        if not np.array_equal(x[0], y[0]):
            raise ValueError("Four differs across runs")
        return np.stack([y[0], x[1], y[1]])

    shared = dict(actual=new.data.actual, noise=new.data.noise, index=ids)
    for key in B.Data._fields:
        if key not in shared:
            shared[key] = stack(getattr(old.data, key), getattr(new.data, key),
                                key in ("last", "target", "displayed", "prediction"))
    return B.Live(B.Data(**shared), new.duration, stack(old.opening, new.opening, True),
                  stack(old.band, new.band), stack(old.right, new.right), stack(old.shortcut, new.shortcut))


def live_rows(old, new):
    previous = B.counts(old, shortcut=2)
    current = B.counts(new, shortcut=3)
    return tuple(np.stack([b[0], a[1], b[1], b[2]]) for a, b in zip(previous, current, strict=True))


def scores(prior, out):
    a, b = [B.scores(json.loads((path/"summary.json").read_text())) for path in (prior, out)]
    if not np.array_equal(a[:, :, 0], b[:, :, 0]):
        raise ValueError("Different scores for Four")
    return np.stack([b[:, :, 0], a[:, :, 1], b[:, :, 1], b[:, :, 2]], axis=2)


def accuracy(old, new, results, path):
    errors, rows, frames = live_rows(old, new)
    im = Image.new("RGB", (1920, 3032), P.SURFACE)
    draw = ImageDraw.Draw(im)

    def text(x, y, value, size=15, color=P.INK, bold=False, anchor="lm"):
        label(draw, round(x*2), round(y*2), value, size*2, color, bold, anchor)

    def cell(x, y, width, value, passed=None):
        bg, ink = ("#eaf0f6", P.INK) if passed is None else (("#d9f2e8", B.TEAL) if passed else ("#fce8da", B.ORANGE))
        draw.rectangle((x*2-width+3, 2*y-32, x*2+width-3, 2*y+32), fill=bg)
        text(x, y, value, 15, ink, True, "mm")

    text(20, 33, "Should a quicker switch require a third cue?", 25, P.INK, True)
    text(20, 75, "Four ignores the strip. Two and Three can switch early if each required win also has a supporting cue.")
    text(20, 105, "Shuffled tests Three on reordered strips. Without a shortcut, all four policies require four consecutive wins.")
    text(20, 152, "Live R and N errors after the first 6,000 windows", 20, P.INK, True)
    colors = ("#785398", "#ae4e19", "#336aa5", "#556268")
    for x, name, color in zip((20, 248, 494, 747), ("During bursts", "After bursts", "Real changes", "Other windows"), colors, strict=True):
        draw.rectangle((2*x, 380, 2*x+28, 408), fill=color)
        text(x+22, 197, name, 15, P.INK, True)
    scale = 456/max(1, errors.sum(1).max())
    for k, name in enumerate(ROWS):
        y = 250+40*k
        text(20, y, name, 16, P.INK, True)
        x = 113
        for v, color in zip(errors[k], colors, strict=True):
            end = x+v*scale
            if v:
                draw.rectangle((round(2*x), 2*y-23, round(2*end), 2*y+23), fill=color)
            x = end
        for j, v in enumerate((*errors[k], errors[k].sum())):
            text(614+j*71, y, f"{v:,}", 15, colors[j] if j < 4 else P.INK, True, "mm")
    for j, hdr in enumerate(("During", "After", "Change", "Other", "Total")):
        text(614+j*71, 221, hdr, 13, P.MUTED_INK, True, "mm")
    text(20, 412, "Bars count wrong letters at +7. After and Change cover the first eight clean windows after each event.")
    text(20, 462, "What each shortcut saved and cost compared with Four", 19, P.INK, True)
    for j, hdr in enumerate(("Saved", "Lost", "Net saved", "False", "Fast", "Windows", "Frames")):
        text(168+119*j, 506, hdr, 14, P.MUTED_INK, True, "mm")
    for k, name in enumerate(ROWS):
        y = 543+36*k
        text(20, y, name, 15, P.INK, True)
        saved = int(errors[0, 2])-int(errors[k, 2])
        cost = int(errors[k, :2].sum())-int(errors[0, :2].sum())
        net = int(errors[0].sum())-int(errors[k].sum())
        for j, value in enumerate((f"{saved:,}", f"{cost:,}", f"{net:+,}" if net else "0", *rows[k, 3:])):
            cell(168+119*j, y, 119, value, net > 0 if j == 2 and net else None)
    text(20, 693, "Saved counts letters rescued on changes. Lost counts extra errors during bursts and recovery. Net covers all R/N.")
    text(20, 722, "False counts switches to a wrong path. Fast counts shortcuts on real changes. Means cover all 11 changes.")

    text(20, 768, "Frames through each decision, by first window of the new rule", 18, P.INK, True)
    for j, i in enumerate(new.data.switches()):
        text(145+69*j, 807, f"{i+1:,}", 13, P.MUTED_INK, True, "mm")
    text(20, 807, "Window", 14, P.MUTED_INK, True)
    text(908, 807, "≤100", 14, P.MUTED_INK, True, "mm")
    for k, name in enumerate(ROWS):
        y = 845+36*k
        text(20, y, name, 15, P.INK, True)
        for j, v in enumerate(frames[k]):
            cell(145+69*j, y, 69, str(v) if v >= 0 else "—", 0 <= v <= 100)
        text(908, y, f"{((frames[k] >= 0) & (frames[k] <= 100)).sum()} / 11", 15, P.INK, True, "mm")
    text(20, 995, "Green means within the 100-frame reference. Each window includes the input and eight feedback frames.")

    text(20, 1044, "Held-out predictions after 63,000 windows", 20, P.INK, True)
    for k, (name, color) in enumerate((("Clean feedback", B.BLUE), ("48 reversals in 20 bursts", B.TEAL))):
        x = 320+415*k
        text(x, 1088, name, 17, color, True, "mm")
        draw.line((2*x-392, 2207, 2*x+392, 2207), fill=color, width=4)
        for j, hdr in enumerate(("Joint %", "48 frames", "64 frames", "Errors")):
            text(x-153+102*j, 1129, hdr, 14, P.MUTED_INK, True, "mm")
    for k, name in enumerate(ROWS):
        y = 1166+36*k
        text(20, y, name, 15, P.INK, True)
        for b in range(2):
            for j, v in enumerate(results[-1, b, k]):
                cell(167+415*b+102*j, y, 102, f"{v:.2f}" if j < 3 else f"{v:,.0f}",
                     v >= (95 if j == 0 else 90) if j < 3 else None)
    text(20, 1318, "Joint credit requires both orders on R, N and S. Targets are 95% overall and 90% at each unseen delay.")
    text(20, 1347, "Errors count individual R and N letters. Scores use the underlying truth at +7 and include every transition.")

    text(20, 1396, "Letters saved against Four on the test with bursts", 18, P.INK, True)
    saved = results[-1, 1, 0, -1]-results[-1, 1, :, -1]
    for j, name in enumerate(ROWS[1:]):
        x = 20+310*j
        text(x, 1448, name, 16, P.INK, True)
        cell(x+174, 1448, 164, f"{saved[j+1]:+,.0f}", bool(saved[j+1] > 0) if saved[j+1] else None)
    im.resize((960, 1516), Image.Resampling.LANCZOS).quantize(224, dither=Image.Dither.NONE).save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized accuracy figure")


def render(out, prior):
    old, new = B.load(prior), B.load(out)
    events = examples(old, new)
    combined = matched(old, new, events)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    accuracy(old, new, scores(prior, out), out/"images"/"accuracy.png")
    B.movie(out/"videos"/"forecast.mp4", combined, events, POLICIES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    render(**vars(parser.parse_args()))
