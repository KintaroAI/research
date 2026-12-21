"""Tasks 00264–267. Matched forecasts of old and new skills on fixed open examples."""
import argparse
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

import cross_media as C
from folio_media import BG, BLANK, CARD, DIM, GOLD, GREEN, INK, label, symbol, tile
import readme_images as P
import recall_media as R


RATE = ("Quarter",)
THIRD = ("Standard", "Reduced", "Dual")
REPLAY = ("DualReplay",)
LONG = ("Long", "LongSlow")
GAP = [0, 3000, 12000, 48000, 96000, 144000, 192000, 240000]
NEW = [0, 500, 3000, 12000, 24000, 48000, 72000, 96000]
VISITS = [0, 40000, 81000, 122000, 163000, 204000, 245000, 246000]
EXTENSION = [0, 120000, 260000, 385000, 510000, 635000, 760000]
TRIPLE_SIZE = (1792, 1408)


def schedule(out, spacing, replay, consolidate, absence, discs):
    choices = [arms for arms in (RATE, THIRD, REPLAY, LONG)
               if any((out/arm/"info.json").exists() for arm in arms)]
    if len(choices) != 1:
        raise ValueError("Expected one balance experiment")
    arms = choices[0]
    saves = {RATE: GAP, THIRD: NEW, REPLAY: VISITS, LONG: EXTENSION}[arms]
    plan = {arm: (out/arm, saves) for arm in arms}
    if arms == RATE:
        plan["Live"] = consolidate/"Live", GAP
        plan["G240"] = spacing/"G240", [0, 240000]
    elif arms == REPLAY:
        plan["Replay"] = replay/"Replay", VISITS
        plan["Live"] = consolidate/"Live", GAP
    elif arms == LONG:
        plan["Main"] = absence/"Main", EXTENSION
        plan["Fork"] = discs/"Run", [960000]
    for arm, (folder, ticks) in plan.items():
        info = json.loads((folder/"info.json").read_text())
        if set(info["tests"]) != ({"A", "D", "Discs"} if arms == THIRD else {"A", "Discs"}):
            raise ValueError(f"Wrong worlds for {arm}")
        if arm in ("G240", "Fork"):
            if not set(ticks).issubset(info["saves"]):
                raise ValueError(f"Missing control for {arm}")
        elif info["saves"] != ticks:
            raise ValueError(f"Wrong checkpoint times for {arm}")
    return arms, plan


def trial(arms):
    if arms == RATE:
        stages = [R.Stage(name, [(arm, t) for t in (0, 48000, 144000, 240000)]+[("G240", 240000)],
                          ["Start", "48k", "144k", "240k", "G240 at 240k"])
                  for arm, name in (("Quarter", "Quarter · smaller step"), ("Live", "Live · fast and slow"))]
        return R.Trial("Can a smaller step preserve Discs?",
                       "Train on A alone. Quarter uses one fourth of the usual AdamW rate. Live uses fast and slow weights.",
                       "G240 is the same ordinary AdamW control at the usual rate after 240k A ticks, before any return.", stages)
    if arms == THIRD:
        stages = [R.Stage(name, [(arm, t) for arm in arms], list(arms))
                  for t, name in ((0, "Before learning D"), (12000, "After 12k D ticks"), (96000, "After 96k D ticks"))]
        return R.Trial("Learning a third world",
                       "Train on D alone. A moves each letter right. D changes the letter in place. Discs tests motion.",
                       "Standard uses ordinary AdamW. Reduced takes a quarter step. Dual uses fast and slow weights.", stages)
    if arms == REPLAY:
        stages = [R.Stage(name, [(arm, t) for t in (0, 40000, 245000, 246000)]+[("Live", 240000)],
                          ["Start", "Before 1", "Before 6", "After 6", "Live · 240k"])
                  for arm, name in (("Replay", "Replay · ordinary AdamW"), ("DualReplay", "DualReplay · fast and slow"))]
        return R.Trial("Does replay add to slow weights?",
                       "Each 40k block of A is followed by a 1k replay of past Discs. Live uses fast and slow weights without replay.",
                       "Before 6 and Live both follow 240k A ticks. The replay arms have also seen 5k replay ticks at that point.", stages)
    stages = [R.Stage(name, [(arm, t) for arm in ("Main", "Long", "LongSlow")], ["Main", "Long", "Slow only"])
              for t, name in ((0, "240k A ticks"), (260000, "500k A ticks"), (760000, "1M A ticks"))]
    return R.Trial("One million ticks away from Discs",
                   "Main uses ordinary AdamW on a 3090. Long uses fast and slow weights on a 4090. Both train on A alone.",
                   "Slow only reads Long without its fast residual. Rebuilt uses the 4090 codec output. Times include the first 240k.", stages)


def checkpoint(key):
    arm, t = key
    if arm == "Fork":
        return "Original fork · before A alone"
    if arm in ("Main", "Long", "LongSlow"):
        return ("Slow only" if arm == "LongSlow" else arm)+f" · {t+240000:,} A ticks"
    if arm in ("DualReplay", "Replay"):
        name = {0: "start", 246000: "after replay 6"}.get(t, f"before replay {VISITS.index(t)}")
        return f"{arm} · {name} · {t//1000}k total"
    return f"{arm} · {t:,} {'D' if arm in THIRD else 'A'} ticks"


def load(arms, plan):
    """Compare forecasts across archives, using the new run for the displayed codec control."""
    examples = [[] for _ in R.AGES]
    for arm, (folder, saves) in plan.items():
        pages = [C.read_pages(folder, test, saves) for test in (("A", "D") if arms == THIRD else ("A",))]
        motion = C.read_discs(folder, saves)[0]
        for i, age in enumerate(R.AGES):
            row = [grid[age][i] for grid in pages]+[motion[i]]
            if len({s.recording for s in row}) != 1:
                raise ValueError("Mismatched recordings")
            if arms == THIRD:
                np.testing.assert_array_equal(row[0].history[-1], row[1].history[-1])
            if not examples[i]:
                examples[i] = [s._replace(forecasts={}) for s in row]
            for base, source in zip(examples[i], row, strict=True):
                np.testing.assert_array_equal(base.history, source.history)
                np.testing.assert_array_equal(base.actual.pixels, source.actual.pixels)
                # vm248 and vm241 used a different GPU for reconstruction.
                if arm not in ("Main", "Fork"):
                    np.testing.assert_array_equal(base.optical.pixels, source.optical.pixels)
                base.forecasts.update({(arm, t): clip for t, clip in source.forecasts.items()})
    return examples


def joint(triple, stage, h):
    both = [C.paired(triple[:2], h, key) for key in stage.keys]
    return [f"{hit}/{n}" if n else "Same targets" for hit, n in both]


def third_still(spec, examples, path):
    # Use the first preselected case for both stages, as in the two-world studies.
    samples = examples[0]
    im = Image.new("RGB", (960, 1490), P.SURFACE)
    d = ImageDraw.Draw(im)
    label(d, 16, 28, spec.title, 25, P.INK, True)
    label(d, 16, 66, spec.description, 15, P.MUTED_INK)
    label(d, 16, 92, spec.detail, 15, P.MUTED_INK)
    for i, stage in enumerate((spec.stages[0], spec.stages[-1])):
        y = 184+648*i
        label(d, 16, y-55, stage.name, 18, P.INK, True)
        label(d, 944, y-55, f"Recording {samples[0].recording}    /    Letter age {samples[0].age}",
              15, P.MUTED_INK, True, "rm")
        for row, s in enumerate(samples):
            top = y+172*row
            h = 8 if s.test == "Discs" else 7
            label(d, 10, top+48, C.NAMES[s.test], 14, P.INK, True)
            label(d, 10, top+78, f"Frame +{h}", 14, P.MUTED_INK)
            for j, (heading, pixels, note) in enumerate(R.row_data(s, stage, h)):
                x = 116+140*j
                if not row:
                    label(d, x+64, y-21, heading, 14, P.INK, True, "mm")
                im.paste(tile(pixels, 128), (x, top))
                if note:
                    label(d, x+64, top+146, note, 13, P.INK, anchor="mm")
        label(d, 16, y+530, "Both A and D correct where the two targets differ", 15, P.INK, True)
        for j, score in enumerate(joint(samples, stage, 7)):
            label(d, 600+140*j, y+530, score, 16, P.INK, True, "mm")
        d.line((16, y+555, 944, y+555), fill=P.GRID, width=2)
    label(d, 16, 1422, "Rebuilt passes the true clip through the frozen codec. Clear hits closely match the correct glyph.",
          15, P.INK)
    label(d, 16, 1457, "Food counts solid discs detected within two pixels of their true centers. Scores are for this example.",
          15, P.MUTED_INK)
    im.convert("L").save(path, optimize=True)
    if path.stat().st_size >= 200000:
        raise ValueError("Oversized third-world figure")


def third_frame(spec, samples, stage, h):
    im = Image.new("RGB", TRIPLE_SIZE, BG)
    d = ImageDraw.Draw(im)
    a = samples[0]
    label(d, 24, 45, spec.title, 34, INK, True)
    label(d, 1768, 45, f"Recording {a.recording}    /    Letter age {a.age}    /    First change at +{7-a.age}",
          22, GOLD, True, "rm")
    label(d, 24, 107, spec.description, 22, DIM)
    d.line((24, 145, 1768, 145), fill=CARD, width=2)
    if h is not None and h <= 0:
        hints = ("Shift right in reading order", "Substitute in place", "Track the solid food discs")
        for j, s in enumerate(samples):
            mid = 304+592*j
            label(d, mid, 220, C.NAMES[s.test], 28, INK, True, "mm")
            label(d, mid, 276, hints[j], 22, DIM, anchor="mm")
            im.paste(tile(s.history[h+23], 512), (mid-256, 325))
            for k in range(24):
                x, y = mid-270+68*(k%8), 889+68*(k//8)
                if k <= h+23:
                    im.paste(tile(s.history[k], 64), (x, y))
                else:
                    d.rectangle((x, y, x+63, y+63), fill=CARD)
                if k == h+23:
                    d.rectangle((x-2, y-2, x+65, y+65), outline=GOLD, width=2)
        label(d, 24, 1160, f"Observation {24+h} of 24", 25, GOLD, True)
        label(d, 24, 1245, "A and D finish with the same page. Each forecast uses all 24 observations to predict eight frames together.",
              24, INK)
    else:
        label(d, 24, 185, stage.name, 25, GOLD, True)
        label(d, 1768, 185, "Scoring frames" if h is None else f"Forecast +{h}", 23, GOLD, True, "rm")
        for i, s in enumerate(samples):
            top = 265+330*i
            t = h or (8 if s.test == "Discs" else 7)
            label(d, 18, top+105, C.NAMES[s.test], 21, INK, True)
            label(d, 18, top+149, f"Frame +{t}", 20, GOLD, True)
            for j, (heading, pixels, note) in enumerate(R.row_data(s, stage, t)):
                x = 180+268*j
                if not i:
                    label(d, x+128, 232, heading, 23, GREEN if j >= 3 else INK, True, "mm")
                im.paste(tile(pixels, 256), (x, top))
                if note:
                    label(d, x+128, top+280, note, 19, INK, True, "mm")
        label(d, 24, 1265, "Both A and D correct where the two targets differ", 23, INK, True)
        for j, score in enumerate(joint(samples, stage, h or 7)):
            label(d, 1112+268*j, 1265, score, 22, GREEN, True, "mm")
        label(d, 24, 1312, "Score letters at +7 and food within two pixels at +8. Rebuilt uses the true future clip.", 21, DIM)
    label(d, 24, 1360, spec.detail, 22, INK)
    return im


def third_gallery_template():
    """Keep the original controls and render both letter rows with the glyph reader."""
    before, marker, after = R.HTML.partition("pair.forEach((s,test)=>{")
    if not marker:
        raise ValueError("Missing gallery row template")
    after = after.replace("(test?'Discs':'A · Shift')", "['A · Shift','D · Replace','Discs'][index]")
    return before+"""
 const [a,b]=pair.map(s=>s.shots), frame=(h||7)-1
 const scores=['left','right'].map(id=>{
  const j=2+Number($(id).value)
  let n=0,correct=0
  a[0].ids[frame].forEach((x,i)=>{
   const y=b[0].ids[frame][i]
   if(x!==y){
    n++
    if(x===a[j].ids[frame][i]&&y===b[j].ids[frame][i])correct++
   }
  })
  return n?correct+'/'+n:'same targets'
 })
 make('strong',main,'Both A and D correct on differing cells   ·   Left '+scores[0]+'   ·   Right '+scores[1])
 pair.forEach((s,index)=>{
  const test=index===2
 """+after


def gallery(arms, spec, examples, path):
    keys = list(examples[0][0].forecasts)
    focus = {RATE: [("Quarter", 240000), ("Live", 240000)],
             THIRD: [("Standard", 96000), ("Dual", 96000)],
             REPLAY: [("DualReplay", 245000), ("Live", 240000)],
             LONG: [("Main", 760000), ("Long", 760000)]}[arms]
    data = dict(description=spec.description, detail=spec.detail, keys=keys, names=[checkpoint(key) for key in keys],
                focus=[keys.index(key) for key in focus],
                examples=[[C.payload(s, keys) for s in group] for group in examples],
                letters=[symbol(i, True) for i in range(BLANK+1)])
    template = third_gallery_template() if arms == THIRD else R.HTML
    html = template.replace("HEADLINE", spec.title).replace("PAYLOAD", json.dumps(data, separators=(",", ":")))
    path.write_text(html, encoding="utf-8")


def render(out, spacing, replay, consolidate, absence, discs):
    arms, plan = schedule(out, spacing, replay, consolidate, absence, discs)
    spec, examples = trial(arms), load(arms, plan)
    (out/"videos").mkdir(exist_ok=True)
    (out/"images").mkdir(exist_ok=True)
    gallery(arms, spec, examples, out/"comparison.html")
    size, frame, still = (TRIPLE_SIZE, third_frame, third_still) if arms == THIRD else (R.SIZE, R.frame, R.still)
    still(spec, examples, out/"images"/"forecast.png")
    movie = imageio_ffmpeg.write_frames(str(out/"videos"/"forecast.mp4"), size, fps=12, codec="libx264",
                                        quality=None, output_params=["-crf", "10", "-threads", "2"])
    movie.send(None)
    try:
        for group in examples:
            for stage, h, repeats in R.sequence(spec):
                rgb = frame(spec, group, stage, h).tobytes()
                for _ in range(repeats):
                    movie.send(rgb)
    finally:
        movie.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "spacing", "replay", "consolidate", "absence", "discs"):
        parser.add_argument("--"+name, type=Path, required=True)
    render(**vars(parser.parse_args()))
