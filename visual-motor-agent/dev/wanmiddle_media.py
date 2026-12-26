"""Task 00472. Inspect native and pooled reconstructions at four Wan input sizes."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np

from boardvision_media import NOTE, TEXT, save_chart, sheet
from cursor_media import FPS, png
from eight_media import AMBER, BLUE, MINT, WORDS, coordinate
from priming_audit import require
from wancursor_media import BITS, ROSE, START, calls, cursor, describe
import wanscale_media as prior


SIZES = ("64", "128", "192", "256")
KEYS = ("original", *SIZES)
TITLES = ("Original", *("Wan · "+k+" px" for k in SIZES))
COLORS = (TEXT, AMBER, BLUE, "#d9b4ff", MINT)
VIDEO = (1536, 864)
STEPS = 8


def read(out, parent, previous):
    with np.load(parent/"Warm.npz", allow_pickle=False) as f:
        native = {"original": f["target"], "64": f["Wan"]}
        actions = f["actions"]
    for size in SIZES[1:]:
        folder = out if size == "192" else previous
        native[size] = np.load(folder/f"native_{size}.npy", mmap_mode="r", allow_pickle=False)
        require(native[size].shape == (180, 32, int(size), int(size)) and native[size].dtype == np.uint8,
                "Unexpected resolution")
    with np.load(out/"scores.npz", allow_pickle=False) as f:
        scores = dict(f)
    pooled = {"original": native["original"], **{key: scores[key+"_pooled"] for key in SIZES}}
    np.testing.assert_array_equal(native["64"], pooled["64"])
    report = json.loads((out/"summary.json").read_text())
    return native, pooled, analyze(actions, scores), summarize(scores, report)


def analyze(actions, scores):
    """Read the same three earlier sizes, plus the 3 × 3 footprint."""
    data = prior.analyze(actions, scores)
    readout = calls(scores["192_pooled"])
    truth, labels = scores["truth"], scores["192_labels"]
    loc = cursor(labels)
    np.testing.assert_array_equal(loc == data["location"], scores["192_cursor"])
    np.testing.assert_array_equal(readout == actions, scores["192_command"])
    data["192"] = dict(call=readout, cursor=loc, peak=scores["192_peak"], wrong=(labels != truth) @ BITS)
    return data


def summarize(scores, report):
    groups = {}
    overlap = scores["overlap"][:, START:]
    for name, mask in (("all", np.ones_like(scores["overlap"])), ("tail", np.ones_like(overlap)),
                       ("overlap", overlap), ("separate", ~overlap)):
        rows = []
        for title, key in prior.METRICS:
            clip = key == "all_joint"
            if clip and name in ("overlap", "separate"):
                continue
            if clip and name == "all":
                title = "32 exact boards and commands"
            values, pairs, fields = {}, {}, {}
            for size in SIZES:
                source = scores[size+"_"+("joint" if clip else key)][:, -mask.shape[1]:]
                fields[size] = source.all(-1) if clip else source[mask]
                values[size] = int(fields[size].sum())
                require(values[size] == report[size][name][key], "Incorrect score for "+size)
            for a, b in combinations(SIZES, 2):
                pair = a+"_"+b
                x, y = fields[a], fields[b]
                pairs[pair] = [int((~x & y).sum()), int((x & ~y).sum())]
                q = report["paired"][pair][name][key]
                require(pairs[pair] == [q["gained"], q["lost"]], "Unmatched change for "+pair)
            rows.append(dict(title=title, key=key, count=fields["64"].size, values=values, pairs=pairs))
        groups[name] = rows
    groups["latent"] = [int(report[k]["latent_values"]) for k in SIZES]
    return groups


def examples(v):
    result = {}
    old, middle, high = [(v[k]["wrong"][:, START:] == 0) &
                         (v[k]["call"][:, START:] == v["actions"][:, START:]) for k in SIZES[1:]]
    overlap = v["overlap"][:, START:]
    for name, mask in (("Separate", ~overlap), ("On ring", overlap), ("128 miss fixed", ~old & middle),
                       ("192 miss fixed", ~middle & high), ("192 error", ~middle), ("192 regression", old & ~middle),
                       ("192 clip restored", ~old.all(-1)[:, None] & middle.all(-1)[:, None]),
                       ("Click", v["actions"][:, START:] == 4)):
        ids = np.argwhere(mask)
        if len(ids):
            i, t = map(int, ids[0])
            result[name] = (i, START+t)
    return result


def strips(native, pooled, i):
    """One compact, lossless strip per resolution and an additional matched scoring strip."""
    r = {"pooled": png(np.stack([pooled[k][i, -STEPS:] for k in KEYS]).reshape(-1, 64))}
    for k in SIZES[1:]:
        selected = native[k][i, -STEPS:]
        prior.check_pooled(selected, pooled[k][i, -STEPS:])
        r["native"+k] = png(selected.reshape(-1, int(k)))
    return r


def page(template, content):
    base = Path(__file__).with_name("wancursor_media.html").read_text()
    html = template.read_text()
    require(html.count("__PAYLOAD__") == html.count("__STYLE__") == base.count("<style>") == 1, "Missing viewer")
    html = html.replace("__STYLE__", base.split("<style>", 1)[1].split("</style>", 1)[0])
    return html.replace("__PAYLOAD__", json.dumps(content, separators=(",", ":")))


def dashboard(native, pooled, v, groups):
    cases = examples(v)
    records = []
    for i in prior.gallery(len(v["actions"]), cases):
        row = dict(id=i+1, **strips(native, pooled, i))
        for name in ("actions", "location", "overlap"):
            row[name] = v[name][i, START:].tolist()
        for k in SIZES:
            row[k] = {field: x[i, START:].tolist() for field, x in v[k].items()}
        records.append(row)
    payload = dict(rows=records, groups=groups, examples=cases, words=WORDS, titles=TITLES)
    return page(Path(__file__).with_suffix(".html"), payload)


def detail(image, x, y):
    """Aligned 12-pixel window, at the native scale. A 144-pixel preview is integral at every size."""
    x, y = min(52, max(0, int(x)-6)), min(52, max(0, int(y)-6))
    s = image.shape[0]//64
    return image[y*s:(y+12)*s, x*s:(x+12)*s]


def crop(image, loc):
    return detail(image, 12+8*(loc % 6), 20+8*(loc//6))


def still(native, pooled, v, groups):
    p = sheet((960, 906))
    p.text(30, 30, "VM 00457    /    WAN 2.1", 15, MINT, True)
    p.text(930, 30, "180 matched clips", 15, NOTE, True, "rm")
    p.text(30, 74, "Is a 192 × 192 input enough for Wan?", 28, TEXT, True)
    p.text(30, 110, "The 99% target requires 179 clips with all eight final boards and commands correct.", 16, NOTE)
    for j, k in enumerate(SIZES):
        p.text(506+122*j, 149, k+" px", 16, COLORS[j+1], True, "mm")
    lines = [groups["tail"][0], dict(groups["overlap"][0], title="Cursor on ring"), groups["tail"][3],
             groups["tail"][4], groups["tail"][-1], groups["all"][-1]]
    for j, line in enumerate(lines):
        y = 181+j*30
        p.text(30, y, line["title"], 15, TEXT, True)
        p.text(426, y, f'of {line["count"]:,}', 15, NOTE, False, "rm")
        for k, name in enumerate(SIZES):
            p.text(506+122*k, y, f'{line["values"][name]:,}', 16, COLORS[k+1], True, "mm")
    p.text(30, 364, "Latent values per video", 15, NOTE, True)
    for j, value in enumerate(groups["latent"]):
        p.text(506+122*j, 364, f"{value:,}", 15, NOTE, True, "mm")
    p.box(30, 396, 900, 1, "#364a5a")
    i, t = examples(v)["Separate"]
    loc = v["location"][i, t]
    p.text(30, 430, f'Clip {i+1}    ·    Frame {t+1}    ·    {WORDS[v["actions"][i,t]]}    ·    Cursor {coordinate(loc)}',
           17, TEXT, True)
    p.text(930, 430, "64 × 64 readout", 15, NOTE, True, "rm")
    for j, key in enumerate(KEYS):
        center = 120+180*j
        p.text(center, 473, TITLES[j], 16, COLORS[j], True, "mm")
        p.tile(center-64, 499, 128, pooled[key][i, t])
        k = v[key]["cursor"][i, t] if j else loc
        p.text(center, 653, describe(k), 15, ROSE if k != loc else COLORS[j], True, "mm")
        p.tile(center-72, 684, 144, crop(native[key][i, t], loc))
    p.text(30, 867, "Bottom row    ·    Native pixels around the true cursor. Each crop covers the same area of the board.", 15, NOTE)
    return p


def story(v):
    cases, seen = examples(v), set()
    for name in ("Separate", "On ring", "128 miss fixed", "192 miss fixed", "192 regression", "192 clip restored"):
        if name in cases:
            i, focus = cases[name]
            if i not in seen:
                seen.add(i)
                for t in range(START, 32):
                    yield i, t, False, 2*FPS if t == focus else FPS
                    if t == focus:
                        yield i, t, True, 2*FPS


def movie(out, timeline):
    """Leave room for five full-width views, including the largest 256-pixel frame."""
    writer = imageio_ffmpeg.write_frames(str(out/"videos/forecast.mp4"), VIDEO, fps=FPS, codec="libx264",
                                         quality=None, macro_block_size=8,
                                         output_params=["-crf", "14", "-preset", "veryfast", "-threads", "2",
                                                        "-movflags", "+faststart"])
    writer.send(None)
    try:
        for p, count in timeline:
            frame = p.image.tobytes()
            for _ in range(count):
                writer.send(frame)
    finally:
        writer.close()


def scene(native, pooled, v, i, t, reduced):
    p = sheet(VIDEO)
    loc = v["location"][i, t]
    p.text(42, 39, "VM 00457    /    FROZEN WAN 2.1", 18, MINT, True)
    p.text(1494, 39, f"Clip {i+1}    ·    Frame {t+1} / 32    ·    Tail {t-23} / 8", 18, NOTE, True, "rm")
    p.text(42, 104, "64 × 64 readout" if reduced else "Native reconstructions", 31, TEXT, True)
    status = "    ·    On target" if v["overlap"][i, t] else ""
    p.text(1494, 104, WORDS[v["actions"][i,t]]+"    ·    Cursor "+coordinate(loc)+status, 21, MINT, True, "rm")
    for j, key in enumerate(KEYS):
        x, tint = 44+298*j, COLORS[j]
        image = (pooled if reduced else native)[key][i, t]
        p.text(x+128, 183, TITLES[j], 20, tint, True, "mm")
        p.tile(x, 217, 256, image)
        k = v[key]["cursor"][i, t] if j else loc
        p.text(x+128, 514, describe(k), 18, tint if k == loc else ROSE, True, "mm")
        p.tile(x+56, 561, 144, crop(image, loc))
    p.text(42, 787, "Bottom row    ·    Same crop around the true cursor. Cursor labels always use the 64 × 64 readout.", 19, NOTE)
    return p


def render(out, parent, previous):
    native, pooled, values, groups = read(out, parent, previous)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    save_chart(still(native, pooled, values, groups).image, out/"images/accuracy.png")
    (out/"comparison.html").write_text(dashboard(native, pooled, values, groups))
    movie(out, ((scene(native, pooled, values, i, t, reduced), n) for i, t, reduced, n in story(values)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "parent", "previous"):
        parser.add_argument("--"+key, type=Path, required=True)
    render(**vars(parser.parse_args()))
