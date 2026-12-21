"""Offline, zoomable figures and text for the visual width comparison."""

import argparse
from base64 import b64encode
import json
from pathlib import Path


HEADER = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Vision · Pixel comparisons</title>
<style>
body { margin:0 auto; padding:3% 4%; max-width:960px; background:#101a24; color:#eef2f5; font:17px/1.55 system-ui }
p { color:#c4d1dc; max-width:75ch }
h1,h2 { line-height:1.2 }
h2 { margin-top:42px }
img { max-width:100%; height:auto; cursor:zoom-in }
figure, section { margin:0; overflow:auto }
img.zoom { max-width:none; width:1920px; image-rendering:pixelated; cursor:zoom-out }
strong,a { color:#f6c96d }
table { width:100%; text-align:right; font-variant-numeric:tabular-nums }
td,th { border-bottom:1px solid #35485a; padding:7px 4px }
th:first-child,td:first-child { text-align:left }
</style>
<h1>How much detail survives compression?</h1>
<p>Each clip has four 64 × 64 frames. Each code has 16 spatial positions.
Compare <a href="#width">channel counts</a>, <a href="#motion">motion estimates after reconstruction</a>
or <a href="#squares">moving squares</a>.</p>
<p>Click an image to zoom. Scroll to inspect the enlarged pixels, then click to reset.</p>"""


def figure(path, name):
    data = b64encode(path.read_bytes()).decode()
    return f"""<figure><img alt="{name}" src="data:image/png;base64,{data}"
             tabindex="0" role="button" onclick="this.classList.toggle('zoom')"
             onkeydown="if(event.key==='Enter') this.click()"></figure>"""


def table(names, rows):
    header = "".join(f"<th>{name}</th>" for name in names)
    body = "".join("<tr>" + "".join(f"<td>{x}</td>" for x in row) + "</tr>" for row in rows)
    return f"<section><table><tr>{header}</tr>{body}</table></section>"


def motion(out):
    split = json.loads((out / "split.json").read_text())
    recent = json.loads((out / "motion.json").read_text())["total"]
    projection = json.loads((out / "projection.json").read_text())

    def percent(r):
        return f"{r['within_two'] / r['n']:.2%}"

    yield """<h2 id="motion">Why are the letters sharper?</h2>
<p>The 64-channel model gets repeated glyphs on a fixed grid. A food disc moves between pixels.
The checks inside other discs stay aligned with the screen while the outline moves.
Those two kinds of edge use the very same shades. At 100% the average brightness jump is fully recovered.
A value above 100% means a slight overshoot.</p>"""
    labels = [
        ("Newly printed symbol", "text", "new"),
        ("Inside the checker pattern", "discs", "checker_interior"),
        ("Outer edge of the checker disc", "discs", "checker_rim"),
        ("Solid food disc", "discs", "food"),
    ]
    yield table(
        ["Edge", "Contrast recovered"],
        [[name, f"{split[world][key]['contrast_pct']:.2f}%"] for name, world, key in labels],
    )
    yield """<h2>How much motion is still visible?</h2>
<p>A tracker found the two solid discs in the first and last frames of each four-frame observation.
We measured the error in their movement and projected that movement 16 ticks forward in a straight line.
Each column counts estimates within two pixels of the simulator’s value.</p>"""
    rows = []
    for key, title in (("original", "Original frames"), ("reconstructed", "Reconstructed frames")):
        r = projection[key]
        rows.append([title, percent(recent[key]), percent(r["straight"]), percent(r["all"])])
    yield table(["Input", "Observed motion", "+16 if straight", "+16 all tracks"], rows)
    yield """<p>On 452 of 2,048 tracks, motion stayed constant across all 19 intervals.
We used that information only to group results after scoring. A small error in measured motion grows
when carried forward. This tracker uses four frames. The Transformer has 24 frames of encoded input
and can use information the decoder leaves out.</p>"""


def write(out, example):
    images = out / "images"
    data = json.loads((out / "width.json").read_text())["widths"]
    rows = []
    for width in ("16", "32", "64", "128"):
        r = data[width]
        rows.append(
            [
                width,
                r["code_bytes"] // 1024,
                f"{r['mean_edge_rmse']:.2f}",
                f"{r['edges']['discs']['contrast_pct']:.2f}%",
            ]
        )
    parts = [
        HEADER,
        """<h2>Where the images differ</h2><p>Matching details from frame 16.
The two right columns amplify each reconstruction’s absolute error by four.</p>""",
        figure(images / "detail.png", "Original, 16 and 128 channels with enlarged errors"),
        """<h2 id="width">All four channel counts</h2>
<p>The <strong>32-channel</strong> code halves storage compared with 64 channels, with 3% more error
along edges. The contrast column combines all edges in the Discs world, including dots and checks.</p>""",
        table(["Channels", "KiB / clip", "Mean edge error", "Disc contrast"], rows),
        figure(images / "width.png", "Reconstruction at four widths"),
        *motion(out),
        """<h2 id="squares">Unfamiliar moving squares</h2>
<p>The last column used moving squares during training.
The other four learned on Breakout, Discs and printed Shakespeare.</p>""",
        figure(images / "squares.png", "Square reconstructions"),
        """<h2>Familiar squares, 16 frames ahead</h2>
<p>Only this last figure contains a learned forecast. The middle panel uses the real four frames.
The right panel uses only the preceding 24 frames.</p>""",
        figure(example, "True frames, reconstruction and prediction"),
        "</html>",
    ]
    (out / "comparison.html").write_text("\n".join(parts) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--example", type=Path, required=True)
    write(**vars(cli.parse_args()))
