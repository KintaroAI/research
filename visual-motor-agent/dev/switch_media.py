"""Two histories ending on the same visible grid. Read training labels from the run."""
import argparse
from itertools import groupby
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

from folio_media import BG, CARD, DIM, GOLD, GREEN, INK, label, strip, symbol, tile
from held_media import scan, timing
import readme_images as R
import shift_data as D
import shift_media as M


TESTS = ("right", "left")
DIRECTION = {"R": "Right", "L": "Left"}


def labels(info):
    """A save at t follows the episode ending at t. Tick zero has no training episode."""
    saves, sequence = info["saves"], info["directions"]
    if (len(saves) < 2 or saves != sorted(set(saves)) or any(t < 0 or t % 500 for t in saves)
            or saves[-1] != 500*len(sequence) or set(sequence)-set(DIRECTION)
            or set(info["tests"]) != set(TESTS)):
        raise ValueError("Expected both histories and ordered saves at completed episode boundaries")
    return {t: f"{t:,} · {DIRECTION[sequence[t//500-1]]}" if t else "0 · Initial" for t in saves}


def load(out):
    folder = out/"Run"
    info = json.loads((folder/"info.json").read_text())
    titles = labels(info)
    examples = {}
    for test in TESTS:
        ref = D.exam(test)

        def archive(name):
            with np.load(folder/f"{test}_{name}.npz", allow_pickle=False) as data:
                x = data["pixels"]
                if x.shape != (7, 128, 8, 64, 64) or x.dtype != np.uint8:
                    raise ValueError("Invalid image archive")
                return [[M.clip(x[p, i].copy(), None) for i in M.CASES] for p in range(7)]

        optical = archive("optical")
        forecasts = {t: archive(f"forecast_{t}") for t in titles}
        examples[test] = []
        for p in range(7):
            group = []
            for n, i in enumerate(M.CASES):
                past, future = ref["history"][p, i], ref["future"][p, i]
                actual = scan(D.render(future))
                np.testing.assert_array_equal(actual.ids, M.GLYPHS[future])
                group.append(M.Scene(test, info["mode"], p, int(ref["recordings"][i]), D.render(past),
                                     M.GLYPHS[past], actual, optical[p][n], {t: a[p][n] for t, a in forecasts.items()}))
            examples[test].append(group)
    for right, left in zip(*examples.values(), strict=True):
        for r, l in zip(right, left, strict=True):
            np.testing.assert_array_equal(r.history[-1], l.history[-1])
            for s, step in ((r, 1), (l, -1)):
                np.testing.assert_array_equal(s.actual.ids[6], np.roll(s.order[-1], step))
    return examples, info["name"], titles


def panels(s, h):
    """Last two checkpoints in time order, independent of which direction came last."""
    t = h-1
    result = [(s.history[-1], f"‘a’ in cell {int(s.order[-1].argmin())+1}"),
              (s.actual.pixels[t], f"‘a’ in cell {int(s.actual.ids[t].argmin())+1}")]
    for c in (s.optical, *list(s.forecasts.values())[-2:]):
        ok = c.ids[t] == s.actual.ids[t]
        result.append((c.pixels[t], f"{ok.sum()}/16 hits · {(ok & c.clear[t]).sum()} clear"))
    return result


def paired(pair, h, tick):
    t = h-1
    r, l = [s.forecasts[tick].ids[t] == s.actual.ids[t] for s in pair]
    return int((r & l).sum())


def columns(titles):
    return ("Last input", "Actual", "Reconstruction", *list(titles.values())[-2:])


def frame(pair, name, titles, h):
    s = pair[0]
    im = Image.new("RGB", M.SIZE, BG)
    d = ImageDraw.Draw(im)
    label(d, 24, 38, "Same last page, opposite directions", 32, INK, True)
    label(d, 1640, 38, f"{name}    /    Recording {s.recording}    /    Phase {s.phase}", 22, GOLD, True, "rm")
    label(d, 24, 93, "Watch ‘a’ move one cell in reading order. The last cell connects to the first.", 21, DIM)
    label(d, 1640, 93, f"First shift at +{7-s.phase}    /    Compare at +7", 21, GOLD, True, "rm")
    d.line((24, 125, 1640, 125), fill=CARD, width=2)
    if h <= 0:
        i = h+23
        for a, sample in enumerate(pair):
            x = 32+832*a
            label(d, x, 173, f"Moving {sample.test}", 25, INK, True)
            label(d, x+768, 173, f"Observation {24+h} of 24", 21, GOLD, True, "rm")
            im.paste(tile(sample.history[i], 384), (x, 225))
            for k in range(24):
                xx, yy = x+390+64*(k%6), 254+88*(k//6)
                d.rectangle((xx, yy, xx+59, yy+59), fill=CARD)
                if k <= i:
                    im.paste(tile(sample.history[k], 60), (xx, yy))
                if k == i:
                    d.rectangle((xx-2, yy-2, xx+61, yy+61), outline=GOLD, width=2)
            M.ring(d, x, 683, 768, sample.order[i])
        label(d, 24, 795, "The two histories end on identical grids. The model has to infer motion from earlier frames.",
              23, INK)
        label(d, 24, 872, "Each test uses 24 observed frames to predict eight frames together. Weights stay fixed during testing.",
              20, DIM)
        return im

    stage = ("Unchanged page", "First shift", "Second shift")[(s.phase+h)//7]
    label(d, 24, 167, f"Forecast +{h}    /    {stage}", 24, GOLD, True)
    label(d, 1640, 167, "The two forecast columns show training ticks and the last direction trained.",
          21, DIM, anchor="rm")
    for j, text in enumerate(columns(titles)):
        label(d, 356+286*j, 223, text, 22, GREEN if j >= 3 else INK, True, "mm")
    for i, sample in enumerate(pair):
        y = 251+307*i
        label(d, 24, y+101, "Test moving", 20, DIM)
        label(d, 24, y+143, sample.test.title(), 30, INK, True)
        for j, (image, note) in enumerate(panels(sample, h)):
            x = 228+286*j
            im.paste(tile(image, 256), (x, y))
            label(d, x+128, y+277, note, 19, GOLD if j < 2 else INK, True, "mm")
    d.line((24, 859, 1640, 859), fill=CARD, width=2)
    label(d, 24, 887, "Correct under both histories at the same cell", 22, INK, True)
    for j, tick in enumerate(list(titles)[-2:]):
        label(d, 1214+j*286, 887, f"{paired(pair, h, tick)}/16", 24, GREEN, True, "mm")
    label(d, 24, 930, "Only the reconstruction uses real future frames. At +7 a correct pair requires opposite shifts.",
          19, DIM)
    return im


def still(examples, name, titles, path):
    im = Image.new("RGB", (960, 1136), R.SURFACE)
    d = ImageDraw.Draw(im)
    label(d, 20, 32, "Can the same last page lead to two different forecasts?", 24, R.INK, True)
    label(d, 20, 71, f"{name}    /    At +7 each letter must move one cell in the direction seen earlier.", 16, R.MUTED_INK)
    for i, (phase, n) in enumerate(((0, 2), (6, 1))):
        pair = [examples[k][phase][n] for k in TESTS]
        y = 182+i*469
        label(d, 20, y-65, f"Recording {pair[0].recording}    /    Phase {phase}    /    First shift at +{7-phase}",
              17, R.INK, True)
        for j, title in enumerate(columns(titles)):
            label(d, 216+161*j, y-26, title, 14, R.INK, True, "mm")
        for a, sample in enumerate(pair):
            top = y+175*a
            label(d, 20, top+41, "Test moving", 15, R.MUTED_INK)
            label(d, 20, top+72, sample.test.title(), 19, R.INK, True)
            for j, (image, note) in enumerate(panels(sample, 7)):
                mid = 216+161*j
                im.paste(tile(image, 128), (mid-64, top))
                label(d, mid, top+146, note, 13, R.MUTED_INK, anchor="mm")
        label(d, 20, y+363, "Correct under both histories at the same cell", 16, R.INK, True)
        for j, tick in enumerate(list(titles)[-2:]):
            label(d, 699+161*j, y+363, f"{paired(pair, 7, tick)}/16", 16, R.INK, True, "mm")
        d.line((20, y+385, 940, y+385), fill=R.GRID, width=2)
    label(d, 20, 1068, "The final two columns identify the training tick and last direction trained. Test directions label the rows.",
          15, R.INK)
    label(d, 20, 1106, "Only the reconstruction uses the real future. Clear hits require a close pixel match to the correct letter.",
          15, R.MUTED_INK)
    im.save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Comparison exceeds 200 kB")


def gallery(examples, name, titles, path):
    """Keep the original shift gallery controls, replacing the schedule and paired readout."""
    def pack(s):
        clips = [dict(image=strip(c.pixels), ids=c.ids.tolist(), clear=c.clear.tolist())
                 for c in (s.actual, s.optical, *s.forecasts.values())]
        return dict(history=strip(s.history), order=s.order.tolist(), clips=clips)

    data = dict(name=name, ticks=list(titles), labels=list(titles.values()),
                letters=[symbol(i, True) for i in range(M.BLANK+1)],
                recordings=[s.recording for s in examples["right"][0]],
                tests={k: [[pack(s) for s in group] for group in rows] for k, rows in examples.items()})
    # Reuse the offline layout, lossless frame strips, input scrubber and glyph overlays.
    head = M.HTML[:M.HTML.index("data.ticks.forEach")]
    body = M.HTML[M.HTML.index("const views="):]
    head = head.replace(",ret=!!data.tests.left", "")
    head = head[:head.index("Hits use the same reader")] + (
        "Clear hits require a close pixel match to the correct letter. The paired score counts cells correct "
        "under both histories. At +7 the two correct letters always differ.</p>\n"
    ) + head[head.index('<script type="application/json"'):]
    setup = """
data.labels.forEach((text,i)=>$('#tick').add(new Option(text,i)));
$('#rec').value=2;$('#phase').value=3;$('#tick').value=data.ticks.length-1;
$('#training').textContent=data.name+' · Checkpoints show the training tick and last direction trained. '+
 'Compare the two forecasts below. The last input is identical and the earlier frames reveal the direction.';
"""
    summary = """
 if(h>0){
  const tested=views.map(({test})=>{
   const clips=data.tests[test][p][$('#rec').value].clips;
   return clips[2+tick].ids[h-1].map((v,k)=>v===clips[0].ids[h-1][k]);
  });
  const joint=tested[0].filter((hit,k)=>hit&&tested[1][k]).length;
  $('#status').textContent+=' · '+joint+'/16 correct under both histories';
 }
"""
    body = body.replace(" for(const {article,cols,test} of views){", summary+" for(const {article,cols,test} of views){")
    payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text((head+setup+body).replace("PAYLOAD", payload), encoding="utf-8")


def render(out):
    examples, name, titles = load(out)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    still(examples, name, titles, out/"images"/"forecast.png")
    gallery(examples, name, titles, out/"comparison.html")
    movie = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"), M.SIZE, fps=12, codec="libx264",
                                         quality=None, output_params=["-crf", "10", "-threads", "2"])
    movie.send(None)
    try:
        for p in range(7):
            pair = [examples[k][p][p % len(M.CASES)] for k in TESTS]
            for h, repeats in groupby(timing(p)):
                rgb = frame(pair, name, titles, h).tobytes()
                for _ in repeats:
                    movie.send(rgb)
    finally:
        movie.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
