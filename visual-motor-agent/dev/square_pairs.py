"""Task 00426. Compare saved first-click counts on the same 180 layouts."""
import argparse
import json
from pathlib import Path

import command_media as media
from cursor_media import NOTE, PINE, RUST, INK
from priming_audit import require
from square_media import LIFE, NAMES


GROUPS = (("Initial demonstrations", 0, (2000, 6000, 12000, 24000, 48000, 100000)),
          ("Updates away", 100000, (8, 16, 32, 500, 10000, 200000)),
          ("Return demonstrations", 300000, (32, 100, 500, 2000, 6000, 12000)))


def chart(arms):
    p = media.page(dict(number=411), "Letters and squares on the same cursor trials",
                   "First click within 12 decisions")
    for j, (text, ink) in enumerate((("Letters", RUST), ("Squares", PINE))):
        x = 40+j*122
        p.box(x, 125, 18, 15, ink, 2)
        p.text(x+26, 133, text, 18, ink, True)
    p.text(1240, 133, "Each pair uses the same 180 starts. The dotted line marks 80%.",
           18, NOTE, False, "rm")
    for j, (label, base, ticks) in enumerate(GROUPS):
        x = 216+j*345
        p.text(x+164, 179, label, 19, INK, True, "mm")
        for i, t in enumerate(ticks):
            p.text(x+27+55*i, 210, media.compact(t), 16, NOTE, True, "mm")
        for n, arm in enumerate(LIFE):
            y = 325+111*n
            if j == 0:
                p.text(30, y-43, NAMES[arm], 17, INK, True)
                for height, value in ((86, "100%"), (0, "0%")):
                    p.text(x-8, y-height, value, 14, NOTE, False, "rm")
            p.box(x, y-90, 330, 91, "#ffffff", 4)
            for i in range(x, x+330, 7):
                p.pen.line((i, y-69, i+3, y-69), "#99aca6", 1)
            for i, t in enumerate(ticks):
                row = arms[arm][str(base+t)]
                for k, (condition, color) in enumerate((("letters", RUST), ("squares", PINE))):
                    hit = row[condition]["hit"]
                    require(row[condition]["n"] == 180 and 0 <= hit <= 180, "Invalid paired counts")
                    height = round(86*hit/180)
                    if hit:
                        height = max(height, 1)
                        p.box(x+9+55*i+20*k, y-height, 16, height, color, 1)
            p.pen.line((x, y, x+330, y), "#c8d1ce", 1)
    p.text(30, 695, "Selected checkpoints are equally spaced. Updates away span 100k Discs then 100k Breakout. One run per setting.",
           17, NOTE)
    return p.image


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    (out/"images").mkdir(exist_ok=True)
    chart(json.loads((out/"comparison.json").read_text())["arms"]).save(out/"images/letters.png")
