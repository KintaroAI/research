"""Task 00452. Inspect individual frames of board reconstructions at matched noise levels."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from cursor_media import FPS, Page, png
from cursortemp_media import video
from priming_audit import require


N = 612
TICKS = (500, 3000, 6000, 12000, 20000)
SIGMAS = (0, 25, 50, 75)
GROUPS = {"blocked": "Obstacle", "empty": "Open board", "overlap": "Overlap"}
COMMANDS = {"U": "Up", "D": "Down", "L": "Left", "R": "Right", "C": "Click", "?": "Unlit"}
LABELS = ("Original", "Input", "Shared", "Clean", "Denoise")
BG, TEXT, NOTE = "#10151c", "#f1f5f8", "#adc0ce"
COLORS = (TEXT, "#efb777", "#c1c9d7", "#91baff", "#63e4bd")
COUNT = 5


def selection(starts, groups, actions):
    """One of every command per group plus its unlit twin. Select by layout before seeing outputs."""
    require(len(starts) == 2*N and np.array_equal(starts[:N], starts[N:])
            and np.array_equal(groups[:N], groups[N:]) and np.all(actions[:N] == b"?"),
            "Unmatched lit and unlit layouts")
    rows = []
    for kind in GROUPS:
        candidates = np.flatnonzero(groups[:N] == kind.encode())
        for j, a in enumerate("UDLRC"):
            pool = candidates[actions[N+candidates] == a.encode()]
            require(len(pool), "Missing command")
            # Two adjacent placements at the center of the original 72 paired obstacle tests.
            if kind == "blocked" and j < 2:
                i = 210+j
                require(i in pool, "Different demonstration sample")
            else:
                i = int(pool[round((len(pool)-1)*(j+.5)/COUNT)])
            rows.append(dict(index=i, start=starts[i].tolist(), group=kind, action=a))
    return rows


def subset(source, indices):
    require(source.shape == (2*N, 4, 64, 64) and source.dtype == np.uint8, "Bad reconstruction shape")
    return source[indices]


def collect(out):
    with np.load(out/"samples.npz", allow_pickle=False) as f:
        rows = selection(f["starts"], f["group"], f["actions"])
        ids = np.array([row["index"] for row in rows])
        ids = np.concatenate((ids, ids+N))
        data = {k: subset(f[k], ids) for k in ("target", *(f"input_{s}" for s in SIGMAS))}
    require(np.array_equal(data["target"], data["input_0"]), "Clean inputs must match")
    for arm, ages in (("Shared", (0,)), ("Clean", TICKS), ("Denoise", TICKS)):
        for age in ages:
            for sigma in SIGMAS:
                key = f"{arm}_{age}_{sigma}"
                with np.load(out/"recon"/f"{key}.npz", allow_pickle=False) as f:
                    data[key] = subset(f["frames"], ids)
    return rows, data


def atlas(frames):
    """Each row of the atlas holds the four original byte images of one clip."""
    require(frames.shape[1:] == (4, 64, 64) and frames.dtype == np.uint8, "Bad atlas")
    return frames.transpose(0, 2, 1, 3).reshape(-1, 256)


def dashboard(out, rows, data):
    payload = dict(rows=rows, labels=LABELS, colors=COLORS, groups=GROUPS, commands=COMMANDS,
                   sigmas=SIGMAS, ticks=TICKS, tiles={k: png(atlas(v)) for k, v in data.items()})
    html = Path(__file__).with_suffix(".html").read_text()
    require(html.count("__PAYLOAD__") == 1, "Missing viewer data")
    (out/"comparison.html").write_text(html.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":"))))


def center(cell):
    return 12+8*(cell % 6), 20+8*(cell//6)


def position(start):
    """Show the cursor and nearby objects together when they fit in a 16-pixel crop."""
    c, g, b = start
    x, y = center(c)
    u, v = center(g)
    if abs(x-u) <= 8 and abs(y-v) <= 8:
        x, y = (x+u)//2, (y+v)//2
    return min(48, x-8), min(48, y-8)


def frame(data, i, sigma, t, age=TICKS[-1]):
    keys = ("target", f"input_{sigma}", f"Shared_0_{sigma}", f"Clean_{age}_{sigma}", f"Denoise_{age}_{sigma}")
    return [data[k][i, t] for k in keys]


def sheet(size):
    p = Page()
    p.image = Image.new("RGB", size, BG)
    p.pen = ImageDraw.Draw(p.image)
    return p


def matrix(p, boards, xy, y, side):
    """Two rows of native pixels. Use integer nearest-neighbor scaling for every image."""
    x0, y0 = xy
    width = p.image.width
    spacing = (width-40)//5
    gap = 42
    for j, (label, board, color) in enumerate(zip(LABELS, boards, COLORS, strict=True)):
        mid = 20+spacing*j+spacing//2
        x = mid-side//2
        p.box(x-1, y-1, side+1, side+1, "#40515e", 1)
        p.text(mid, y-24, label, 17 if side == 128 else 20, color, True, "mm")
        p.tile(x, y, side, board)
        crop = board[y0:y0+16, x0:x0+16]
        p.tile(x, y+side+gap, side, crop)
    p.text(width//2, y+side+gap//2, "Same 16 × 16 area enlarged 4×", 15, NOTE, False, "mm")


def still(rows, data):
    p = sheet((960, 960))
    p.text(35, 32, "VM 00437    /    BOARD VISION", 15, COLORS[-1], True)
    p.text(925, 32, "Obstacle    /    Up    /    Frame 1 of 4", 15, NOTE, True, "rm")
    p.text(35, 76, "One board, two input conditions", 30, TEXT, True)
    p.text(35, 118, "Shared is the original model. Clean and Denoise each received 20,000 updates on board images.", 16, NOTE)
    for sigma, y in ((0, 220), (50, 642)):
        p.box(35, y-70, 890, 1, "#3c4d58")
        p.text(35, y-58, "Clean input" if not sigma else "Noisy input", 18, TEXT, True)
        p.text(925, y-58, f"σ = {sigma} gray levels", 16, COLORS[1], False, "rm")
        matrix(p, frame(data, len(rows), sigma, 0), position(rows[0]["start"]), y, 128)
    return p


def save_chart(image, path):
    # A grayscale fallback preserves every board pixel even if color encoding is too large.
    image.save(path, optimize=True)
    if path.stat().st_size >= 200000:
        image.convert("L").save(path, optimize=True)
    require(path.stat().st_size < 200000 and image.width <= 960, "Oversized board comparison")


def scene(rows, data, i, sigma, t):
    p = sheet((1280, 720))
    row = rows[i % len(rows)]
    action = row["action"] if i >= len(rows) else "?"
    p.text(40, 36, "VM 00437    /    BOARD VISION", 18, COLORS[-1], True)
    p.text(1240, 36, f'Layout {row["index"]+1}    /    Frame {t+1} of 4', 18, NOTE, True, "rm")
    p.text(40, 88, GROUPS[row["group"]]+"   ·   "+COMMANDS[action], 32, TEXT, True)
    p.text(1240, 88, "Clean input" if not sigma else f"Noise   σ = {sigma} / 255", 24, COLORS[1], True, "rm")
    matrix(p, frame(data, i, sigma, t), position(row["start"]), 165, 192)
    p.text(40, 637, "Shared is the original vision model. Clean and Denoise trained for 20,000 updates on matching boards.", 19, TEXT)
    p.text(40, 679, "Independent clips. Each command lights one square. The cursor stays fixed because these are reconstructions.", 17, NOTE)
    return p


def moments(n):
    """A matched noise sweep and independent clips covering all five commands and unlit boards."""
    for sigma in SIGMAS:
        yield n, sigma, 0, 4
    for i in (0, n+1, n+COUNT+2, n+COUNT+3, n+2*COUNT+4):
        for sigma in ((25,) if i in (n+1, n+COUNT+3) else (0, 50)):
            for t in range(4):
                yield i, sigma, t, 2 if t in (0, 3) else 1


def render(out):
    rows, data = collect(out)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    save_chart(still(rows, data).image, out/"images/accuracy.png")
    dashboard(out, rows, data)
    video(out, ((scene(rows, data, i, sigma, t), duration*FPS)
                for i, sigma, t, duration in moments(len(rows))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(**vars(parser.parse_args()))
