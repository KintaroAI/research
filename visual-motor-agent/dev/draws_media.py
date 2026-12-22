"""Task 00291. Show two archived events, then accumulate the fresh paired draws."""
import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

import band_media as B
from folio_media import label, tile
import readme_images as P


POLICIES = ("Four", "Two", "Three", "Shuffled")
GOOD, TIE, BAD = "#007363", "#526583", "#b04621"
INK, NOTE, PALE = "#162c45", "#435a71", "#edf2f6"
SIZE, FPS = (1536, 960), 16


def paired(rows):
    """Count each new seed once. The original draw must stay out of the histogram."""
    if [row["seed"] for row in rows] != list(range(1, 513)):
        raise ValueError("Expected 512 fresh cue draws in seed order")
    for row in rows:
        for test in ("live", "bursts"):
            for arm in POLICIES:
                r = row[test][arm]
                for k in ("errors", "false", "wrong_frames", "delay"):
                    if not np.isfinite(r[k]) or r[k] < 0:
                        raise ValueError("Invalid error count or duration")
    saved, false = [], []
    for row in rows:
        base, three = (row["live"][k] for k in ("Four", "Three"))
        delta = base["errors"] - three["errors"]
        if base["errors"] != 706 or delta != 16*(three["saved"]-three["recovery"]):
            raise ValueError("Inconsistent live cost relative to Four")
        saved.append(delta)
        false.append(three["false"])
    return np.array(saved), np.array(false)


class Page:
    """Draw once at double resolution for both the report and the video."""
    def __init__(self, height=600):
        self.image = Image.new("RGB", (1920, 2*height), P.SURFACE)
        self.draw = ImageDraw.Draw(self.image)

    def text(self, x, y, s, size=15, color=INK, bold=False, anchor="lm"):
        label(self.draw, round(2*x), round(2*y), s, 2*size, color, bold, anchor)

    def box(self, x1, y1, x2, y2, color):
        self.draw.rectangle(tuple(round(2*t) for t in (x1, y1, x2, y2)), fill=color)


def distribution(p, saved, n):
    """Fixed axes as the number of completed draws increases."""
    text = p.text
    text(28, 30, "VM 00276    /    LIVE STREAM", 13, GOOD, True)
    text(932, 30, f"{n} of {len(saved)} fresh cue draws", 15, NOTE, True, "rm")
    text(28, 74, "How often do three cues beat waiting for four wins?", 26, INK, True)
    text(28, 115, "Each draw changes only the visual cues and their shuffle. The learned predictors and 11 rule changes stay fixed.")
    bins = np.arange(min(0, saved.min()), max(0, saved.max())+16, 16)
    counts = np.bincount((saved-bins[0])//16, minlength=len(bins))
    height = max(10, int(np.ceil(counts.max()/10))*10)
    freq = np.bincount((saved[:n]-bins[0])//16, minlength=len(bins))
    for k, (name, color, mask) in enumerate((("Four ahead", BAD, bins < 0), ("Tie", TIE, bins == 0),
                                            ("Three ahead", GOOD, bins > 0))):
        x = 28+304*k
        p.box(x, 147, x+294, 205, PALE)
        p.box(x, 147, x+4, 205, color)
        text(x+16, 176, name, 16, color, True)
        total = int(freq[mask].sum())
        text(x+280, 176, f"{total}  ·  {total/n:.1%}", 16, INK, True, "rm")
    text(28, 243, "Draws", 14, NOTE, True)
    text(932, 243, f"Mean saving for Three   {saved[:n].mean():+.1f} letters", 15, INK, True, "rm")
    base, scale = 474, 193/height
    for h in (0, height//2, height):
        y = base-h*scale
        p.box(63, y, 932, y+1, P.GRID)
        text(50, y, str(h), 13, NOTE, False, "rm")
    step = 868/len(bins)
    stride = max(1, int(np.ceil(50/step)))
    for j, (value, cnt) in enumerate(zip(bins, freq, strict=True)):
        x = 63+(j+.5)*step
        color = GOOD if value > 0 else BAD if value < 0 else TIE
        y = base-cnt*scale
        if cnt:
            p.box(x-step*.39, y, x+step*.39, base, color)
            text(x, y-11, str(cnt), 12, color, True, "mm")
        if value % (stride*16) == 0:
            text(x, base+21, f"{value:+d}" if value else "0", 13, color, True, "mm")
    text(480, 535, "Letters saved by Three compared with Four", 17, INK, True, "mm")
    text(480, 573, "Each wrong path costs 16 letters. We set a target for Three to finish ahead on at least 75% of draws.",
         15, NOTE, False, "mm")


def comparison(p, rows, saved, false, top=0):
    text = p.text
    text(28, top+36, "How often does Three finish ahead?", 24, INK, True)
    text(28, top+75, "Draws grouped by how often Three switched away from the correct path on the long stream.")
    fields = (("False switches", 108), ("Draws", 262), ("Three ahead", 432), ("Mean letters saved", 737))
    for title, x in fields:
        text(x, top+117, title, 14, NOTE, True, "mm")
    groups = (false == 0, false == 1, false == 2, false >= 3)
    means = [saved[g].mean() if g.any() else 0 for g in groups]
    scale = 128/max(1, max(map(abs, means)))
    for j, (mask, mean) in enumerate(zip(groups, means, strict=True)):
        y = top+154+38*j
        p.box(28, y-17, 932, y+17, PALE)
        text(108, y, ("0", "1", "2", "3 or more")[j], 15, INK, True, "mm")
        text(262, y, str(mask.sum()), 15, INK, False, "mm")
        p.box(736, y-17, 737, y+17, NOTE)
        if mask.any():
            text(432, y, f"{(saved[mask] > 0).mean():.1%}", 15, INK, True, "mm")
            x = 737+scale*mean
            color = GOOD if mean > 0 else BAD if mean < 0 else TIE
            p.box(min(737, x), y-9, max(737, x), y+9, color)
            text(x+(8 if mean >= 0 else -8), y, f"{mean:+.1f}", 14, color, True, "lm" if mean >= 0 else "rm")
    text(28, top+322, "When rule changes become more frequent", 21, INK, True)
    text(28, top+361, "Means across all draws. The long stream has 11 changes and 130 bursts. The held-out test has 48 changes and 20 bursts.", 14)
    for j, title in enumerate(("Long stream", "Held-out test")):
        x = 344+393*j
        text(x, top+401, title, 16, GOOD, True, "mm")
        p.box(x-190, top+418, x+190, top+419, GOOD)
        for c, name in enumerate(("Letter errors", "False switches", "Delay, frames")):
            text(x+130*(c-1), top+442, name, 13, NOTE, True, "mm")
    for k, arm in enumerate(POLICIES):
        y = top+474+32*k
        text(28, y, "Shuffled Three" if arm == "Shuffled" else arm, 14, INK, True)
        for j, test in enumerate(("live", "bursts")):
            for c, key in enumerate(("errors", "false", "delay")):
                x = 344+393*j+130*(c-1)
                v = np.mean([row[test][arm][key] for row in rows])
                p.box(x-63, y-15, x+63, y+14, PALE)
                text(x, y, f"{v:,.2f}" if key == "false" else f"{v:,.1f}", 15, INK, False, "mm")


def accuracy(rows, saved, false, path):
    p = Page(1260)
    distribution(p, saved, len(saved))
    p.box(28, 600, 932, 601, P.GRID)
    comparison(p, rows, saved, false, 600)
    p.text(28, 1211, "Two and Three can act early if every win has cue support. Shuffled Three uses the same cues in a different order.", 14, NOTE)
    p.text(28, 1236, "Delay counts frames through each genuine switch. Compare errors within each schedule because test lengths differ.", 14, NOTE)
    p.image.resize((960, 1260), Image.Resampling.LANCZOS).quantize(224, dither=Image.Dither.NONE).save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized chart")


def cases(live):
    """Two archived vm-00275 streaks. The first three cues suggest N in both."""
    d = live.data
    changes = d.switches()
    triples = B.bursts(d.noise)[1]
    examples = []
    for indices, rule, n in ((changes, B.N, 5), (triples, B.R, 8)):
        selected = indices[(d.actual[indices] == rule) & live.shortcut[1, indices+2]]
        start = selected[0]
        ids = np.arange(start, start+n)
        if (not np.isin(ids, d.index).all() or not (d.actual[ids] == rule).all()
                or not live.right[1, ids[:3]].all()
                or not (d.route[:2, ids[:3]] == -1).all()
                or not np.array_equal(d.noise[ids], (np.arange(n) < 3) & (rule == B.R))
                or not np.array_equal(d.after[:2, ids[:-1]], d.route[:2, ids[1:]])):
            raise ValueError("Missing or inconsistent archived example")
        examples.append(ids)
    return examples


def event(live, ids, offset, reveal):
    d = live.data
    i = ids[offset]
    preview = np.searchsorted(d.index, i)
    completed = ids[:offset+int(reveal)]
    real = d.actual[i] == B.N
    p = Page()
    text = p.text
    text(28, 29, "VM 00275    /    ORIGINAL CUE DRAW", 13, GOOD, True)
    text(932, 29, f"Window {i+1:,}     ·     {offset+1} of {len(ids)}", 15, NOTE, True, "rm")
    text(28, 73, "The rule changes from R to N" if real else "Three misleading outcomes during rule R", 25, INK, True)
    text(28, 111, "Four waits for four prediction wins. Three can act on three wins if the visual cue backs each one.")
    names = ("Last input", "Four +7", "Three +7", "Feedback +7", "Truth +7")
    fields = (d.last[0], d.prediction[0], d.prediction[1], d.displayed[0], d.target[0])
    for j, (name, view) in enumerate(zip(names, fields, strict=True)):
        x = 112+184*j
        text(x, 153, name, 16, INK, True, "mm")
        if reveal or j < 3:
            p.image.paste(tile(view[preview], 256), (2*x-128, 350))
        else:
            p.box(x-64, 175, x+64, 303, PALE)
            text(x, 239, "?", 35, NOTE, True, "mm")
        if j in (1, 2):
            path = "R" if d.route[j-1, i] == -1 else "N"
            hits = d.hits[j-1, i]
            score = f"   ·   {hits}/16" if reveal else ""
            color = (GOOD if hits == 16 else BAD) if reveal else NOTE
            text(x, 326, f"Path {path}"+score, 15, color, True, "mm")
    if reveal:
        text(664, 326, "Reversed" if d.noise[i] else "Accurate", 15, BAD if d.noise[i] else GOOD, True, "mm")
        text(848, 326, "Rule N" if real else "Rule R", 15, NOTE, True, "mm")
    p.box(28, 360, 932, 477, PALE)
    text(46, 388, "Visual cue", 15, INK, True)
    strip = Image.fromarray(10*(live.band[1, i]-22)+8).resize((384, 46), Image.Resampling.NEAREST)
    p.image.paste(strip, (92, 830))
    text(268, 388, "Brighter side   ·   left suggests R, right suggests N", 14, NOTE)
    for j, u in enumerate(ids):
        x = 287+49*j
        p.box(x-20, 408, x+20, 447, INK if j == offset else P.SURFACE)
        text(x, 427, ("N" if live.right[1, u] else "R") if j <= offset else "·", 17,
             P.SURFACE if j == offset else INK, True, "mm")
    text(738, 388, "Three vs Four", 15, INK, True)
    net = np.diff(d.hits[:2, completed].sum(1, dtype=np.int64))[0]
    text(738, 427, f"{abs(net)} letters "+("lost" if net < 0 else "saved"), 17,
         GOOD if net > 0 else BAD if net < 0 else NOTE, True)
    if not reveal:
        message = "Predictions made. Waiting for the outcome."
    elif d.route[1, i] != d.after[1, i]:
        message = "Three switches to N for the next forecast." if d.after[1, i] == 0 else "Three returns to R on the next forecast."
    elif offset < 3:
        message = ("The N path predicts the feedback better." if offset == 0 else
                   "The N path has now won twice in a row.")
    elif offset == len(ids)-1:
        message = "Both policies now use the same path." if d.route[0, i] == d.route[1, i] else "The policies still disagree."
    else:
        message = "Four now switches to N." if real else "Accurate feedback has resumed. Three still used N for this forecast."
    text(28, 519, message, 18, INK, True)
    text(28, 565, "The strip is magnified. Scores count letters against the true answer seven frames ahead.", 15, NOTE)
    return p


def transition(live):
    d = live.data
    rn = np.isin(d.actual, (B.R, B.N)) & (np.arange(len(d.actual)) >= B.CUTOFF)
    four, three = (16-d.hits[:2, rn]).sum(1, dtype=np.int64)
    if (four, three) != (706, 674):
        raise ValueError("Unexpected original comparison")
    p = Page()
    p.text(28, 62, "VM 00275    /    R AND N AFTER CALIBRATION", 14, GOOD, True)
    p.text(28, 126, "Did the first draw get lucky?", 33, INK, True)
    p.text(28, 184, f"Across {rn.sum():,} forecasts, Three saved {four-three} letters compared with Four.", 21)
    p.text(28, 234, "That amounts to two forecasts. A single false switch can cost more.", 19, NOTE)
    p.box(28, 296, 932, 297, P.GRID)
    p.text(28, 365, "VM 00276    /    FRESH DRAWS", 14, GOOD, True)
    p.text(28, 427, "Replay the same stream with 512 new cue sequences.", 23, INK, True)
    p.text(28, 482, "Each cue has a 75% chance of pointing to the correct path.", 19, NOTE)
    return p


def scenes(live, rows, saved, false):
    for ids in cases(live):
        for j in range(len(ids)):
            yield event(live, ids, j, False), 20 if j == 0 else 7
            yield event(live, ids, j, True), 40 if j == len(ids)-1 else 22
    yield transition(live), 7*FPS
    for n in range(16, len(rows)+1, 16):
        page = Page()
        distribution(page, saved, n)
        yield page, 4*FPS if n == len(rows) else 3
    page = Page()
    comparison(page, rows, saved, false)
    yield page, 8*FPS


def render(out, reference):
    rows = json.loads((out/"draws.json").read_text())
    saved, false = paired(rows)
    live = B.load(reference)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    accuracy(rows, saved, false, out/"images"/"accuracy.png")
    video = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"), SIZE, fps=FPS, codec="libx264",
                                        quality=None, output_params=["-crf", "13", "-preset", "veryfast", "-threads", "2"])
    video.send(None)
    try:
        for p, frames in scenes(live, rows, saved, false):
            frame = p.image.resize(SIZE, Image.Resampling.LANCZOS).tobytes()
            for _ in range(frames):
                video.send(frame)
    finally:
        video.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "reference"):
        parser.add_argument("--"+key, type=Path, required=True)
    render(**vars(parser.parse_args()))
