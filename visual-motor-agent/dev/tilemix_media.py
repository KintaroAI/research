"""Tasks 00412 and 00413. Compare training weights on identical open motion histories."""
import argparse
import json
from pathlib import Path

import numpy as np

from cliptime import TICKS
from draws_media import GOOD, INK, NOTE, PALE, Page
from livefive_media import chart
from motiontime_media import FPS, KINDS, ROWS, movie, originals
from patchlearn_media import ARMS as BASE, IDS, METHODS, chosen
from patchvote_media import place, sprite
from tencontest_media import COLORS


STUDIES = {397: (*BASE, "Shuffled"), 398: (*BASE, "Ratio90", "Ratio100")}
NAMES = dict(Uniform="Uniform", Local="Local", Shuffled="Shuffled", Ratio90="90/10", Ratio100="100/0")
TITLES = {397: "Does it matter where the training weights go?",
          398: "Does stronger competition improve motion forecasts?"}
NOTES = {
    397: "Local emphasizes the patches each model won during training. Shuffled redistributes the same weights randomly at each step. Uniform weights every patch equally.",
    398: "Uniform starts at 50/50. Local gives winning and losing patches a 75/25 ratio. The two stronger settings use 90/10 and 100/0. Each model’s weights are normalized separately.",
}


def load_forecasts(out, prior, arms, ticks, worlds):
    """Keep evidence and all four readouts in a fixed order across studies and controls."""
    forecasts, scores = {}, {}
    for w in KINDS:
        forecasts[w], scores[w] = {}, {}
        for t in ticks:
            forecasts[w][t] = {}
            scores[w][t] = []
            for a in arms:
                root = prior if prior is not None and a in BASE else out
                forecasts[w][t][a] = chosen(root/w/a/f"forecast_{t}.npz")
                checks = worlds[w][a]["checks"][str(t)]
                scores[w][t].append({m: checks[m]["pct"] for m in METHODS})
    return forecasts, scores


def examples(forecasts, arms):
    result = {}
    for w, ticks in forecasts.items():
        result[w] = {}
        for t, groups in ticks.items():
            result[w][t] = [[dict(images=sprite(r["images"]), whole=r["whole"],
                                  hard=r["hard"].astype(int).ravel().tolist())
                             for r in groups[a]] for a in arms]
    return result


def dashboard(out, study, title, note, inputs, forecasts, scores, arms, ticks, life=None):
    data = dict(study=study, ticks=ticks, kinds=KINDS, rows=ROWS.tolist(), arms=[NAMES[a] for a in arms],
                methods=METHODS, scores=scores, colors=[COLORS[i] for i in IDS],
                records=examples(forecasts, arms), life=life,
                inputs={w: [sprite(s) for s in samples] for w, samples in inputs.items()})
    template = Path(__file__).with_name("tilemix.html").read_text()
    extra = Path(__file__).with_name("tilelife.html").read_text() if life else ""
    for key, value in (("__STUDY__", f"{study:05d}"), ("__TITLE__", title), ("__NOTE__", note),
                       ("__EXTRA__", extra), ("__DATA__", json.dumps(data, separators=(",", ":"), allow_nan=False))):
        if key not in template:
            raise ValueError(f"Missing {key} in comparison template")
        template = template.replace(key, value)
    (out/"comparison.html").write_text(template)


def contrasts(study):
    if study == 397:
        return (("Local", "Shuffled"), ("Shuffled", "Uniform"))
    return (("Ratio90", "Local"), ("Ratio100", "Local"))


def overview(study, worlds):
    p = Page()
    arms = STUDIES[study]
    p.text(26, 28, f"VM {study:05d}    /    PATCH LEARNING", 14, GOOD, True)
    p.text(934, 28, "1,024 histories per world    •    One training sequence", 14, NOTE, True, "rm")
    p.text(26, 67, TITLES[study], 25, INK, True)
    p.text(26, 105, "Centers within two pixels at +8. Scores average six checkpoints from 9k to 24k ticks.", 15, NOTE)
    p.text(26, 168, "Training", 15, NOTE, True)
    for j, (w, kinds) in enumerate(KINDS.items()):
        x = 156+399*j
        p.box(x-36, 124, x+267, 151, PALE)
        p.box(x+272, 124, x+345, 151, PALE)
        p.text(x+116, 139, f"{w}  ·  {kinds[0]}", 16, INK, True, "mm")
        p.text(x+309, 139, kinds[1].title(), 14, NOTE, True, "mm")
        for k, m in enumerate((*METHODS, "Hard")):
            xx = x+77*k
            if k == 3:
                p.box(xx-37, 154, xx+37, 183+32*len(arms), "#e0f3eb")
            p.text(xx, 168, m, 14, GOOD if k == 3 else NOTE, True, "mm")
            for i, a in enumerate(arms):
                y = 200+32*i
                if j == k == 0:
                    p.text(26, y, NAMES[a], 15, INK, True)
                v = worlds[w][a]["mean"][m]["pct"][kinds[int(k == 4)]]
                p.text(xx, y, f"{v:.2f}%", 14, GOOD if k == 3 else INK, k == 3, "mm")
    p.text(26, 341, "Whole uses one model per image. Hard chooses one per patch. Both use errors on earlier frames.", 14, NOTE)
    p.text(26, 382, "Change in Hard accuracy at each checkpoint", 19, INK, True)
    p.text(934, 382, "Percentage points", 14, NOTE, False, "rm")
    for j, t in enumerate((*TICKS[-6:], None)):
        x = 313+96*j
        p.text(x, 416, f"{t//1000}k" if t else "Mean", 14, NOTE, True, "mm")
        for i, (left, right) in enumerate(contrasts(study)):
            for k, (w, kinds) in enumerate(KINDS.items()):
                y = 448+34*(2*i+k)
                if j == 0:
                    desc = f"{kinds[0].title()}   {NAMES[left]} − {NAMES[right]}"
                    p.text(26, y, desc, 14, INK, True)
                vals = [worlds[w][a]["checks"][str(t)] if t else worlds[w][a]["mean"]
                        for a in (left, right)]
                a, b = (v["Hard"]["pct"][kinds[0]] for v in vals)
                p.box(x-45, y-14, x+45, y+14, PALE if t else "#e0f3eb")
                p.text(x, y, f"{a-b:+.2f}", 15, INK, not t, "mm")
    return p


def patch_map(p, x, y, side, choices):
    step = side/8
    for (r, c), bit in np.ndenumerate(choices):
        i = int(bit)
        xx, yy = x+c*step, y+r*step
        p.box(xx, yy, xx+step-.6, yy+step-.6, COLORS[IDS[i]])
        p.text(xx+step/2, yy+step/2, str(IDS[i]+1), 7 if step < 13 else 9, "white", True, "mm")


def panel(study, world, index, tick, refs, data):
    p = Page()
    p.text(26, 28, f"VM {study:05d}    /    {world.upper()}", 14, GOOD, True)
    p.text(934, 28, f"Open history {ROWS[index]+1}   •   {tick:,} training ticks", 15, NOTE, True, "rm")
    p.text(26, 65, "Eight ticks ahead", 25, INK, True)
    detail = ("Shuffled moves the Local training weights to random patches." if study == 397 else
              "Local uses 75/25 weights. Higher ratios favor the winning model.")
    p.text(26, 99, detail, 14, NOTE)
    p.text(26, 127, "The map shows which model supplies each patch in Hard.", 14, NOTE)
    for i, key in enumerate((23, 31)):
        x = 693+130*i
        place(p, x, 44, 92, refs[index, key])
        p.text(x+46, 150, ("Last input", "Truth +8")[i], 13, NOTE, True, "mm")
    for j, name in enumerate(("T8", "T10", "Whole", "Patch map", "Hard")):
        p.text(270+146*j, 172, name, 15, COLORS[IDS[j]] if j < 2 else NOTE, True, "mm")
    height = 400//len(data)
    side = height-9
    for i, (arm, records) in enumerate(data.items()):
        y = 188+i*height
        row = records[index]
        p.text(26, y+side*.23, NAMES[arm], 17, INK, True)
        p.text(26, y+side*.5, f'Whole uses {METHODS[row["whole"]]}', 14, NOTE)
        p.text(26, y+side*.76, f'T10 gets {row["hard"].sum()} / 64', 14, NOTE)
        for j, key in enumerate((0, 1, 2, None, 3)):
            x = 270+146*j-side//2
            if key is None:
                patch_map(p, x, y, side, row["hard"])
            else:
                place(p, x, y, side, row["images"][key])
    return p


def pages(first, study, inputs, forecasts):
    yield first, 7*FPS
    for w in KINDS:
        for i in (0, 10, 21, 31):
            for tick in (6000, TICKS[-1]):
                yield panel(study, w, i, tick, inputs[w], forecasts[w][tick]), 4*FPS
    yield first, 7*FPS


def render(out, prior, study):
    info = json.loads((out/"summary.json").read_text())
    arms = STUDIES[study]
    if info["study"] != study or tuple(info["methods"]) != arms or tuple(info["ticks"]) != TICKS:
        raise ValueError("Unexpected study, training arms or checkpoints")
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    first = overview(study, info["worlds"])
    chart([first], out/"images/accuracy.png")
    inputs = originals()
    forecasts, scores = load_forecasts(out, prior, arms, TICKS, info["worlds"])
    dashboard(out, study, TITLES[study], NOTES[study], inputs, forecasts, scores, arms, TICKS)
    movie(out, pages(first, study, inputs, forecasts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=int, required=True, choices=STUDIES)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    render(**vars(parser.parse_args()))
