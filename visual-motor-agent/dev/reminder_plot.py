"""Plot every scheduled pre-visit score from task 00259, with the endpoint separate."""
import argparse
import json
from pathlib import Path

from matplotlib.font_manager import FontProperties, findfont
from PIL import Image, ImageDraw, ImageFont


INK, BLUE, DIM = "#142238", "#115D92", "#46576A"
PALE, GRID, ACCENT = "#F3F7FA", "#D6E0E8", "#A44B1F"
WIDTH, HEIGHT, SCALE = 960, 672, 2


def render(summary):
    arms = summary["arms"]
    checks = summary["decision"]["schedules"]
    start = arms["G240"]["checkpoints"]["0"]["pct"]["Discs"]
    floor = start-10
    image = Image.new("RGB", (WIDTH*SCALE, HEIGHT*SCALE), "white")
    draw = ImageDraw.Draw(image)
    fonts = {}

    def text(x, y, string, size=15, bold=False, color=INK, anchor="lm"):
        if (size, bold) not in fonts:
            name = findfont(FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal"))
            fonts[size, bold] = ImageFont.truetype(name, SCALE*size)
        draw.text((SCALE*x, SCALE*y), string, color, font=fonts[size, bold], anchor=anchor)

    def rule(x1, y1, x2, y2, color=GRID):
        draw.line([SCALE*x1, SCALE*y1, SCALE*x2, SCALE*y2], fill=color, width=SCALE)

    def dot(x, y):
        draw.ellipse(((x-4)*SCALE, (y-4)*SCALE, (x+4)*SCALE, (y+4)*SCALE), fill=BLUE)

    text(28, 35, "How well did the model remember Discs between visits?", 25, True)
    text(28, 70, "Every schedule uses 240,000 letter ticks and 6,000 Discs ticks. Each row has the same 0–65% scale.", 16, color=DIM)
    dot(33, 106)
    text(48, 106, "Food accuracy just before each visit", 15, True, BLUE)
    rule(425, 106, 454, 106, ACCENT)
    text(462, 106, f"{floor:.2f}% minimum for protection", 15, color=ACCENT)
    text(28, 153, "Letter ticks", 15, True)
    text(28, 173, "per gap", 15, color=DIM)
    text(145, 153, "Discs ticks", 15, True)
    text(145, 173, "per visit", 15, color=DIM)
    text(510, 149, "Total letter ticks since alternation", 15, True, INK, "mm")
    for x, a, b in [(792, "Worst", "before"), (896, "After", "last visit")]:
        text(x, 153, a, 15, True, INK, "mm")
        text(x, 173, b, 15, False, DIM, "mm")
    for i in range(5):
        text(282+114*i, 174, f"{60*i}k" if i else "0", 13, False, DIM, "mm")
    for i, gap in enumerate((240000, 120000, 60000, 40000, 20000)):
        top = 190+i*80
        if i%2 == 0:
            draw.rectangle([0, top*SCALE, WIDTH*SCALE, (top+80)*SCALE], PALE)
        label = f"G{gap//1000}"
        record = checks[label]
        visits = record["visits"]
        if [r["a_ticks"] for r in visits] != list(range(gap, 240001, gap)):
            raise ValueError("Missing visit or wrong ordering")
        text(28, top+40, f"{gap:,}", 18, True)
        text(145, top+40, f"{gap//40:,}", 18)
        bottom = top+72
        for j in range(5):
            rule(282+j*114, top+7, 282+j*114, bottom)
        rule(282, bottom, 738, bottom)
        rule(282, bottom-floor, 738, bottom-floor, ACCENT)
        for visit in visits:
            value = visit["food_pct"]
            if not 0 <= value <= 65:
                raise ValueError("Score outside the chart limits")
            dot(282+456*visit["a_ticks"]/240000, bottom-value)
        text(792, top+40, f"{record['worst_food_pct']:.2f}%", 18, True, BLUE, "mm")
        text(896, top+40, f"{record['endpoint_food_pct']:.2f}%", 18, True, INK, "mm")
    text(28, 616, f"All schedules started at {start:.2f}%. Accuracy measures food centers within two pixels eight frames ahead.", 15, color=DIM)
    text(28, 644, "Only the last column includes all 6,000 Discs ticks. More frequent visits give more chances for a low score.", 15, color=DIM)
    return image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    chart = render(json.loads((out/"summary.json").read_text()))
    (out/"images").mkdir(exist_ok=True)
    chart.save(out/"images"/"visits.png", optimize=True)
