"""Task 00470. Compare the same Wan reconstruction with two sizes of cursor."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import NOTE, TEXT, save_chart, sheet
from boardvision_scores import THRESHOLD
from cursor_media import FPS, png
from cursortemp_media import video
from eight_media import AMBER, BLUE, MINT, WORDS, coordinate, totals
from priming_audit import require


KEYS = ("original", "small", "enlarged", "large")
NAMES = ("5 px input", "Wan · 5 px", "9 px input", "Wan · 9 px")
COLORS = (TEXT, AMBER, TEXT, BLUE)
MODELS = ("small", "large")
ROSE = "#ffada2"
BITS = 1 << np.arange(36, dtype=np.int64)
START = 24


def cursor(labels):
    cross = (labels == 1) | (labels == 3)
    count = cross.sum(-1)
    location = np.where(count == 1, cross.argmax(-1), np.where(count, -2, -1))
    return np.where((labels == 5).any(-1), -3, location)


def calls(image):
    sums = totals(image)
    best = sums.max(-1)
    single = (sums == best[..., None]).sum(-1) == 1
    return np.where(best < 64*THRESHOLD, -2, np.where(single, sums.argmax(-1), -1))


def analyze(images, scores):
    actual = images["actions"]
    truth = scores["truth"]
    loc = cursor(truth)
    require((loc >= 0).all(), "Missing reference cursor")
    np.testing.assert_array_equal(scores["overlap"], (truth == 3).any(-1))
    for k in ("original", "enlarged"):
        np.testing.assert_array_equal(calls(images[k]), actual)
    values = dict(actions=actual, location=loc, overlap=scores["overlap"])
    for k in MODELS:
        labels = scores[k+"_labels"]
        board = (labels == truth).all(-1)
        read, decoded = calls(images[k]), cursor(labels)
        for key, predicted in (("cursor", decoded == loc), ("board", board), ("command", read == actual),
                               ("joint", board & (read == actual)), ("forced", scores[k+"_peak"] == loc)):
            np.testing.assert_array_equal(predicted, scores[k+"_"+key])
        values[k] = dict(cursor=decoded, call=read, wrong=(labels != truth) @ BITS, peak=scores[k+"_peak"])
    return values


def summarize(scores):
    """Counts for the eight primary frames. The two overlap groups count frames only."""
    groups = {}
    overlap = scores["overlap"][:, START:]
    for name, mask in (("tail", np.ones_like(overlap)), ("overlap", overlap), ("separate", ~overlap)):
        lines = []
        for title, metric in (("Cursor", "cursor"), ("Ring", "ring"), ("Obstacle", "blocks"),
                              ("Command", "command"), ("Entire board", "board"), ("Board and command", "joint"),
                              ("Forced cursor guess", "forced"), ("Eight exact boards and commands", "all_joint")):
            clip = metric == "all_joint"
            if clip and name != "tail":
                continue
            a, b = [scores[k+"_"+("joint" if clip else metric)][:, START:] for k in MODELS]
            if clip:
                a, b = a.all(-1), b.all(-1)
            else:
                a, b = a[mask], b[mask]
            lines.append(dict(title=title, key=metric, count=a.size, small=int(a.sum()), large=int(b.sum()),
                              gained=int((~a & b).sum()), lost=int((a & ~b).sum())))
        groups[name] = lines
    return groups


def read(out):
    with np.load(out/"Warm.npz", allow_pickle=False) as z:
        images = {k: z[k] for k in (*KEYS, "actions")}
    for k in KEYS:
        require(images[k].shape == (180, 32, 64, 64) and images[k].dtype == np.uint8, "Missing frames")
    with np.load(out/"scores.npz", allow_pickle=False) as z:
        scores = dict(z)
    values, groups = analyze(images, scores), summarize(scores)
    return images, values, groups


def examples(v):
    """First occurrence of each outcome in the scored tail. Both sizes always share the frame."""
    a, b = [v[k]["cursor"] == v["location"] for k in MODELS]
    result = {}
    for name, mask in (("Separate", ~v["overlap"]), ("Overlap", v["overlap"]),
                       ("Cursor gained", ~a & b), ("Cursor lost", a & ~b), ("Both missed", ~a & ~b),
                       ("Both correct", a & b), ("Faint signal", ~b & (v["large"]["peak"] == v["location"])),
                       ("Click", v["actions"] == 4)):
        ids = np.argwhere(mask[:, START:])
        if len(ids):
            i, t = ids[0]
            result[name] = (int(i), int(t)+START)
    return result


def dashboard(images, v, groups):
    records = []
    for i in range(len(v["actions"])):
        row = {k: v[k][i].tolist() for k in ("actions", "location", "overlap")}
        row.update({k: {name: array[i].tolist() for name, array in v[k].items()} for k in MODELS})
        row["image"] = png(np.stack([images[k][i] for k in KEYS]).reshape(-1, 64))
        records.append(row)
    payload = dict(rows=records, titles=NAMES, groups=groups, examples=examples(v), words=WORDS)
    html = Path(__file__).with_suffix(".html").read_text()
    require(html.count("__PAYLOAD__") == 1, "Missing dashboard payload")
    return html.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":")))


def describe(loc):
    return "Cursor "+coordinate(loc) if loc >= 0 else {-1: "No cursor", -2: "Multiple cursors", -3: "Tied cell"}[loc]


def crop(image, loc):
    x, y = 4+8*(int(loc) % 6), min(48, 12+8*(int(loc)//6))
    return image[y:y+16, x:x+16]


def still(images, v, groups):
    p = sheet((960, 938))
    p.text(30, 31, "VM 00455    /    WAN 2.1", 15, MINT, True)
    p.text(930, 31, "180 matched clips", 15, NOTE, True, "rm")
    p.text(30, 76, "Can Wan preserve a larger cursor?", 29, TEXT, True)
    p.text(30, 116, "Same frozen autoencoder, motion and command lights. Cross width and stroke change together.", 15, NOTE)
    for x, name, tint in zip((545, 655, 765, 875), ("5 px", "9 px", "Gained", "Lost"),
                            (AMBER, BLUE, MINT, NOTE), strict=True):
        p.text(x, 155, name, 15, tint, True, "mm")
    lines = [groups["tail"][0], dict(groups["overlap"][0], title="Cursor on the ring"),
             groups["tail"][3], groups["tail"][4], groups["tail"][-1]]
    for j, line in enumerate(lines):
        y = 187+j*30
        p.text(30, y, line["title"], 15, TEXT, True)
        p.text(456, y, f'of {line["count"]:,}', 15, NOTE, False, "rm")
        for x, key, tint in zip((545, 655, 765, 875), ("small", "large", "gained", "lost"),
                                (AMBER, BLUE, MINT, NOTE), strict=True):
            p.text(x, y, f"{line[key]:,}", 16, tint, True, "mm")
    p.box(30, 339, 900, 1, "#364a5a")
    for j, title in enumerate(NAMES):
        p.text(143+224*j, 368, title, 18, COLORS[j], True, "mm")
    cases = examples(v)
    for z, name in enumerate(("Separate", "Overlap")):
        i, t = cases[name]
        y = 397+261*z
        for j, key in enumerate(KEYS):
            x = 47+224*j
            p.tile(x, y, 192, images[key][i, t])
            loc = v[key]["cursor"][i, t] if key in MODELS else v["location"][i, t]
            tint = ROSE if loc != v["location"][i, t] else COLORS[j]
            p.text(x+96, y+213, describe(loc), 15, tint, True, "mm")
        p.text(480, y+238, f'{name}    ·    Clip {i+1}    ·    Frame {t+1}    ·    {WORDS[v["actions"][i,t]]}',
               14, NOTE, False, "mm")
    return p


def story(v):
    picks = examples(v)
    used = set()
    for label in ("Separate", "Overlap", "Cursor gained", "Cursor lost", "Both missed", "Faint signal"):
        if label in picks:
            i, focus = picks[label]
            if i not in used:
                used.add(i)
                for t in range(START, 32):
                    yield i, t, 3*FPS if t == focus else FPS


def scene(images, v, i, t):
    p = sheet((1280, 720))
    loc = v["location"][i, t]
    status = "Cursor on the ring" if v["overlap"][i, t] else "Cursor separate"
    p.text(30, 32, "VM 00455    /    FROZEN WAN 2.1", 17, MINT, True)
    p.text(1250, 32, f"Clip {i+1}    ·    Frame {t+1} / 32    ·    Tail {t-23} / 8", 17, NOTE, True, "rm")
    p.text(30, 81, status+"   ·   "+coordinate(loc), 26, TEXT, True)
    p.text(1250, 81, "Command   ·   "+WORDS[v["actions"][i,t]], 21, MINT, True, "rm")
    for j, key in enumerate(KEYS):
        x, tint = 44+312*j, COLORS[j]
        image = images[key][i, t]
        p.text(x+128, 136, NAMES[j], 20, tint, True, "mm")
        p.tile(x, 164, 256, image)
        k = v[key]["cursor"][i, t] if key in MODELS else loc
        p.text(x+128, 456, describe(k), 18, tint if k == loc else ROSE, True, "mm")
        p.tile(x+64, 490, 128, crop(image, loc))
    p.text(30, 670, "Bottom row    ·    Same 16 × 16 crop at the true cursor. The ring stays on top. No pixels are sharpened.",
           17, NOTE)
    return p


def render(out):
    images, values, groups = read(out)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    save_chart(still(images, values, groups).image, out/"images/accuracy.png")
    (out/"comparison.html").write_text(dashboard(images, values, groups))
    video(out, ((scene(images, values, i, t), n) for i, t, n in story(values)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(**vars(parser.parse_args()))
