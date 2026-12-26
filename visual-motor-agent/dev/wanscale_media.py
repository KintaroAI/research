"""Task 00471. Native Wan frames and the exact 64-pixel readout at three input scales."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import NOTE, TEXT, save_chart, sheet
from cursor_media import FPS, png
from cursortemp_media import video
from eight_media import AMBER, BLUE, MINT, WORDS, coordinate
from priming_audit import require
from wancursor_media import BITS, ROSE, START, calls, cursor, describe


SIZES = (64, 128, 256)
KEYS = ("original", "64", "128", "256")
TITLES = ("Original", "Wan · 64 px", "Wan · 128 px", "Wan · 256 px")
COLORS = (TEXT, AMBER, BLUE, MINT)
METRICS = (("Cursor", "cursor"), ("Ring", "ring"), ("Obstacle", "blocks"), ("Command", "command"),
           ("Entire board", "board"), ("Board and command", "joint"),
           ("Forced cursor guess", "forced"), ("Eight exact boards and commands", "all_joint"))
GALLERY = 32


def read(out, parent):
    with np.load(parent/"Warm.npz", allow_pickle=False) as f:
        native = {"original": f["target"], "64": f["Wan"]}
        actions = f["actions"]
    for size in SIZES[1:]:
        native[str(size)] = np.load(out/f"native_{size}.npy", mmap_mode="r", allow_pickle=False)
    for key, array in native.items():
        size = 64 if key == "original" else int(key)
        require(array.shape == (180, 32, size, size) and array.dtype == np.uint8, "Missing native pixels for "+key)
    with np.load(out/"scores.npz", allow_pickle=False) as f:
        scores = dict(f)
    pooled = {"original": native["original"], **{key: scores[key+"_pooled"] for key in KEYS[1:]}}
    np.testing.assert_array_equal(native["64"], pooled["64"])
    report = json.loads((out/"summary.json").read_text())
    return native, pooled, analyze(actions, scores), summarize(scores, report)


def analyze(actions, scores):
    truth = scores["truth"]
    loc = cursor(truth)
    require((loc >= 0).all(), "Expected one true cursor")
    np.testing.assert_array_equal(scores["overlap"], (truth == 3).any(-1))
    data = dict(actions=actions, location=loc, overlap=scores["overlap"])
    for key in KEYS[1:]:
        labels = scores[key+"_labels"]
        board = (truth == labels).all(-1)
        read = calls(scores[key+"_pooled"])
        decoded = cursor(labels)
        for name, check in (("cursor", decoded == loc), ("command", read == actions), ("board", board),
                            ("joint", board & (read == actions)), ("forced", scores[key+"_peak"] == loc)):
            np.testing.assert_array_equal(check, scores[key+"_"+name])
        data[key] = dict(cursor=decoded, peak=scores[key+"_peak"], call=read, wrong=(truth != labels) @ BITS)
    return data


def summarize(scores, report):
    """Use the same matched frames and separate clip-level counts from single-frame counts."""
    overlap = scores["overlap"][:, START:]
    groups = {}
    for name, select in (("tail", np.ones_like(overlap)), ("overlap", overlap), ("separate", ~overlap)):
        rows = []
        for title, key in METRICS:
            clip = key == "all_joint"
            if clip and name != "tail":
                continue
            measures = {}
            for size in KEYS[1:]:
                m = scores[size+"_"+("joint" if clip else key)][:, START:]
                measures[size] = m.all(-1) if clip else m[select]
            counts = {k: int(v.sum()) for k, v in measures.items()}
            pairs = {}
            for a, b in (("64", "128"), ("64", "256"), ("128", "256")):
                pair = a+"_"+b
                gained, lost = int((~measures[a] & measures[b]).sum()), int((measures[a] & ~measures[b]).sum())
                expected = report["paired"][pair][name][key]
                require(counts[a] == report[a][name][key] and counts[b] == report[b][name][key]
                        and (gained, lost) == (expected["gained"], expected["lost"]), "Unmatched table "+pair)
                pairs[pair] = [gained, lost]
            rows.append(dict(title=title, key=key, count=measures["64"].size, values=counts, pairs=pairs))
        groups[name] = rows
    groups["latent"] = [int(report[k]["latent_values"]) for k in KEYS[1:]]
    return groups


def examples(v):
    """First examples from the scored segment in source order, before selecting a gallery."""
    loc = v["location"][:, START:]
    overlap = v["overlap"][:, START:]
    cmd = v["actions"][:, START:]
    cursor_ok = [(v[k]["cursor"][:, START:] == loc) for k in KEYS[1:]]
    joint = [(v[k]["wrong"][:, START:] == 0) & (v[k]["call"][:, START:] == cmd) for k in KEYS[1:]]
    choices = (
        ("Separate", ~overlap), ("On ring", overlap), ("Click", cmd == 4),
        ("Cursor recovered", ~cursor_ok[0] & cursor_ok[-1]),
        ("128 miss fixed", ~joint[1] & joint[2]), ("256 error", ~joint[2]),
        ("Regression", joint[1] & ~joint[2]), ("Full clip restored", ~joint[0].all(-1)[:, None] & joint[2].all(-1)[:, None]))
    cases = {}
    for name, mask in choices:
        ids = np.argwhere(mask)
        if len(ids):
            i, t = map(int, ids[0])
            cases[name] = (i, t+START)
    return cases


def gallery(n, cases, size=GALLERY):
    required = {i for i, _ in cases.values()}
    others = sorted(set(range(n))-required)
    k = min(size, n)-len(required)
    require(k >= 0 and len(others) >= k, "Bad gallery size")
    extra = [others[int(j)] for j in np.linspace(0, len(others)-1, k).round()]
    return sorted(required | set(extra))


def check_pooled(image, target):
    """Average aligned blocks by integer sums. Round half-integers toward the even byte."""
    side = image.shape[-1]
    factor = side//64
    pixels = image.reshape(-1, 64, factor, 64, factor).sum((2, 4), dtype=np.uint32)
    div = factor*factor
    y, rem = np.divmod(pixels, div)
    y += (2*rem > div) | ((2*rem == div) & (y % 2 == 1))
    np.testing.assert_array_equal(y, target)


def record(native, pooled, v, i):
    r = dict(id=i+1)
    for name in ("actions", "location", "overlap"):
        r[name] = v[name][i, START:].tolist()
    for k in KEYS[1:]:
        r[k] = {field: x[i, START:].tolist() for field, x in v[k].items()}
    # Separate strips avoid upscaling the source or interpolating a single output pixel.
    r["pooled"] = png(np.stack([pooled[k][i, START:] for k in KEYS]).reshape(-1, 64))
    for k in KEYS[2:]:
        selected = native[k][i, START:]
        check_pooled(selected, pooled[k][i, START:])
        r["native"+k] = png(selected.reshape(-1, int(k)))
    return r


def dashboard(native, pooled, v, groups):
    cases = examples(v)
    ids = gallery(len(v["actions"]), cases)
    records = [record(native, pooled, v, i) for i in ids]
    content = dict(rows=records, groups=groups, examples=cases, words=WORDS, titles=TITLES)
    html = Path(__file__).with_suffix(".html").read_text()
    base = Path(__file__).with_name("wancursor_media.html").read_text()
    require(html.count("__PAYLOAD__") == html.count("__STYLE__") == base.count("<style>") == 1, "Missing viewer")
    html = html.replace("__STYLE__", base.split("<style>", 1)[1].split("</style>", 1)[0])
    return html.replace("__PAYLOAD__", json.dumps(content, separators=(",", ":")))


def crop(image, loc):
    """A 16 × 16 area of the original board at the reconstruction's native resolution."""
    scale = image.shape[0]//64
    x, y = 4+8*(int(loc) % 6), min(48, 12+8*(int(loc)//6))
    return image[y*scale:(y+16)*scale, x*scale:(x+16)*scale]


def still(native, pooled, v, groups):
    p = sheet((960, 936))
    p.text(30, 30, "VM 00456    /    WAN 2.1", 15, MINT, True)
    p.text(930, 30, "180 matched clips", 15, NOTE, True, "rm")
    p.text(30, 74, "Can Wan see the cursor on a larger board?", 28, TEXT, True)
    p.text(30, 110, "Every input pixel is repeated on both axes. All scores use the same 64 × 64 board reader.", 16, NOTE)
    for j, k in enumerate(KEYS[1:]):
        p.text(558+146*j, 148, k+" × "+k, 16, COLORS[j+1], True, "mm")
    lines = [groups["tail"][0], dict(groups["overlap"][0], title="Cursor on ring"),
             groups["tail"][3], groups["tail"][4], groups["tail"][-1]]
    for j, line in enumerate(lines):
        y = 179+j*30
        p.text(30, y, line["title"], 15, TEXT, True)
        p.text(445, y, f'of {line["count"]:,}', 15, NOTE, False, "rm")
        for k, name in enumerate(KEYS[1:]):
            p.text(558+146*k, y, f'{line["values"][name]:,}', 16, COLORS[k+1], True, "mm")
    p.text(30, 332, "Latent values per video", 15, NOTE, True)
    for j, value in enumerate(groups["latent"]):
        p.text(558+146*j, 332, f"{value:,}", 15, NOTE, True, "mm")
    p.box(30, 361, 900, 1, "#364a5a")
    i, t = examples(v)["Separate"]
    loc = v["location"][i, t]
    p.text(30, 392, f'Clip {i+1}    ·    Frame {t+1}    ·    {WORDS[v["actions"][i,t]]}    ·    Cursor {coordinate(loc)}',
           17, TEXT, True)
    p.text(930, 392, "64 × 64 readout", 15, NOTE, True, "rm")
    for j, key in enumerate(KEYS):
        x = 47+224*j
        p.text(x+96, 431, TITLES[j], 16, COLORS[j], True, "mm")
        p.tile(x, 454, 192, pooled[key][i, t])
        k = v[key]["cursor"][i, t] if j else loc
        p.text(x+96, 670, describe(k), 15, ROSE if k != loc else COLORS[j], True, "mm")
        p.tile(x, 697, 192, crop(native[key][i, t], loc))
    p.text(30, 915, "Bottom row    ·    Native pixels around the true cursor. Each crop covers the same area of the board.", 15, NOTE)
    return p


def story(v):
    picks, used = examples(v), set()
    for name in ("Separate", "On ring", "Cursor recovered", "256 error", "Regression", "Full clip restored"):
        if name in picks:
            i, focus = picks[name]
            if i in used:
                continue
            used.add(i)
            for t in range(START, 32):
                yield i, t, False, 2*FPS if t == focus else FPS
                if t == focus:
                    yield i, t, True, 2*FPS


def scene(native, pooled, v, i, t, reduced):
    p = sheet((1280, 720))
    loc = v["location"][i, t]
    p.text(30, 32, "VM 00456    /    FROZEN WAN 2.1", 17, MINT, True)
    p.text(1250, 32, f"Clip {i+1}    ·    Frame {t+1} / 32    ·    Tail {t-23} / 8", 17, NOTE, True, "rm")
    p.text(30, 81, "64 × 64 readout" if reduced else "Native reconstructions", 27, TEXT, True)
    status = "    ·    On target" if v["overlap"][i, t] else ""
    p.text(1250, 81, WORDS[v["actions"][i,t]]+"    ·    Cursor "+coordinate(loc)+status, 20, MINT, True, "rm")
    for j, key in enumerate(KEYS):
        x, tint = 44+312*j, COLORS[j]
        image = (pooled if reduced else native)[key][i, t]
        p.text(x+128, 136, TITLES[j], 20, tint, True, "mm")
        p.tile(x, 164, 256, image)
        k = v[key]["cursor"][i, t] if j else loc
        p.text(x+128, 456, describe(k), 18, tint if k == loc else ROSE, True, "mm")
        p.tile(x+64, 490, 128, crop(image, loc))
    p.text(30, 670, "Bottom row    ·    Same crop around the true cursor. Cursor labels always use the 64 × 64 readout.", 17, NOTE)
    return p


def render(out, parent):
    native, pooled, values, groups = read(out, parent)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    save_chart(still(native, pooled, values, groups).image, out/"images/accuracy.png")
    (out/"comparison.html").write_text(dashboard(native, pooled, values, groups))
    video(out, ((scene(native, pooled, values, i, t, reduced), n) for i, t, reduced, n in story(values)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "parent"):
        parser.add_argument("--"+key, type=Path, required=True)
    render(**vars(parser.parse_args()))
