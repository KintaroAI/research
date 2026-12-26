"""Task 00461. Compare saved pixels, the commands above the board and the motion underneath."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import COLORS, NOTE, TEXT, save_chart, sheet
from boardvision_scores import THRESHOLD
from cursor_media import FPS, png
from cursortemp_media import video
from eight_media import WORDS, coordinate, totals
from priming_audit import require
from visionloop_objects import classify


MODELS = ("Moving", "Wan")
NAMES = dict(target="Original", source="Input", Moving="Moving", Wan="Wan 2.1")
MINT, BLUE, AMBER = COLORS[4], COLORS[3], COLORS[1]
COLORS_BY_KEY = dict(target=TEXT, source=AMBER, Moving=BLUE, Wan=MINT)
# Zero-based path IDs shared with the four motion examples in vm444.
DEMO = (15, 43, 42, 67)
CASES = ("Warm", "Clean", "Noisy")
LETTERS = "UDLRC"


def tiles(frames):
    return classify(frames.reshape(-1, 4, 64, 64)).reshape(*frames.shape[:2], 36)


def read(frames, truth):
    counts = totals(frames)
    top = counts.max(-1)
    tied = (counts == top[..., None]).sum(-1) > 1
    winner = np.where(tied, -1, counts.argmax(-1))
    call = np.where(top >= THRESHOLD*64, winner, -2)
    labels = tiles(frames)
    wrong = labels != truth
    cursors = (labels == 1) | (labels == 3)
    location = np.where(cursors.sum(-1) == 1, cursors.argmax(-1), np.where(cursors.any(-1), -2, -1))
    return dict(sums=counts, winner=winner, call=call, wrong=wrong.sum(-1), cursor=location,
                first=np.where(wrong.any(-1), wrong.argmax(-1), -1))


def analyze(inputs):
    """Score the whole collection before selecting clips for the visual examples."""
    a = inputs["actions"]
    require(a.ndim == 2 and a.shape[1] in (4, 32) and ((a >= 0) & (a < 5)).all(), "Bad actions")
    for key in NAMES:
        image = inputs[key]
        require(image.shape == (*a.shape, 64, 64) and image.dtype == np.uint8, "Bad frames for "+key)
    truth = tiles(inputs["target"])
    metrics = {k: read(inputs[k], truth) for k in NAMES}
    actual = metrics["target"]
    require((actual["call"] == a).all() and (actual["cursor"] >= 0).all() and not (truth == 5).any(),
            "Reference does not show the recorded objects or actions")
    return metrics


def summarize(inputs, metrics, start):
    n = len(inputs["actions"])
    info = {}
    for key in MODELS:
        m = metrics[key]
        board = m["wrong"][:, start:] == 0
        action = inputs["actions"][:, start:]
        call = m["call"][:, start:] == action
        winner = m["winner"][:, start:] == action
        joint = board & call
        info[key] = dict(n=n, **{name: int(mask.all(1).sum()) for name, mask in
                                 (("board", board), ("call", call), ("winner", winner), ("joint", joint))})
    return info


def pick(inputs, metrics):
    """First examples of each failure per decoder. Prefer the future segment on long clips."""
    actions = inputs["actions"]
    start = 24 if actions.shape[1] == 32 else 0
    cases = []
    for k in MODELS:
        m = metrics[k]
        for label, error in (("board", m["wrong"] > 0), ("command", m["call"] != actions)):
            rows = np.argwhere(error[:, start:])
            if len(rows):
                i, t = map(int, rows[0])
                cases.append((i, start+t, f"{k} {label} error"))
            elif error.any():
                i, t = map(int, np.argwhere(error)[0])
                cases.append((i, t, f"{k} {label} error"))
    return cases


def record(case, index, inputs, metrics):
    keys = ["target", *(["source"] if case == "Noisy" else []), *MODELS]
    stats = {k: {name: a[index].tolist() for name, a in metrics[k].items()} for k in keys}
    return dict(case=case, index=index, stats=stats, actions=inputs["actions"][index].tolist(),
                images={k: inputs[k][index] for k in keys})


def load(out, case):
    with np.load(out/f"{case}.npz", allow_pickle=False) as z:
        entries = {k: z[k] for k in (*NAMES, "actions")}
    require(entries["actions"].shape == ((180, 32) if case == "Warm" else (792, 4)), "Bad collection")
    if case != "Noisy":
        require(np.array_equal(entries["source"], entries["target"]), "Unexpected input noise")
    return entries


def collect(out):
    records, scores, defaults = {}, {}, {}
    values = {k: load(out, k) for k in CASES}
    for key in ("target", "actions"):
        np.testing.assert_array_equal(values["Clean"][key], values["Noisy"][key])
    metrics = {k: analyze(data) for k, data in values.items()}
    issues = {k: pick(values[k], metrics[k]) for k in CASES}
    long = np.flatnonzero((values["Warm"]["actions"][:, 24:] != 4).all(1))
    warm = [0, *long[:1].tolist(), *(i for i, t, label in issues["Warm"])]
    short = sorted(set(DEMO) | {i % 72 for k in CASES[1:] for i, t, label in issues[k]})
    paths = [i+72*b for b in range(11) for i in short]
    for k in CASES:
        scores[k] = summarize(values[k], metrics[k], 24 if k == "Warm" else 0)
        records[k] = {i: record(k, i, values[k], metrics[k]) for i in (sorted(set(warm)) if k == "Warm" else paths)}
        defaults[k] = issues[k]
    return records, scores, defaults


def dashboard(records, scores, issues):
    rows = {}
    for name, group in records.items():
        rows[name] = {}
        for i, row in group.items():
            metadata = {k: v for k, v in row.items() if k != "images"}
            rows[name][i] = dict(metadata, images={k: png(a.reshape(-1, 64)) for k, a in row["images"].items()})
    data = dict(rows=rows, scores=scores, issues=issues, names=NAMES, threshold=THRESHOLD, words=WORDS)
    page = Path(__file__).with_suffix(".html").read_text()
    require(page.count("__PAYLOAD__") == 1, "Bad viewer template")
    return page.replace("__PAYLOAD__", json.dumps(data, separators=(",", ":")))


def timing(row, t):
    if row["case"] != "Warm":
        return f"Frame {t+1} / 4"
    return f"History {t+1} / 24" if t < 24 else f"Future +{t-23} / 8"


def caption(row):
    i = row["index"]
    if row["case"] == "Warm":
        return f"Sequence {i+1}    /    32 frames"
    noise = "σ 25" if row["case"] == "Noisy" else "Clean"
    return f"Path {i%72+1}    /    {i//72} blocks    /    {noise}"


def notes(row, key, t):
    s = row["stats"][key]
    cursor, diff, call = (s[k][t] for k in ("cursor", "wrong", "call"))
    pos = coordinate(cursor) if cursor >= 0 else ("Missing" if cursor == -1 else "Multiple")
    text = WORDS[call] if call >= 0 else ("Tie" if call == -1 else "Dim")
    return text, pos, ("Exact board" if not diff else f"{diff} cell"+("s" if diff > 1 else "")+" off"), (
        AMBER if call != row["actions"][t] else TEXT), (AMBER if diff else NOTE)


def figure_case(records, issues):
    """A full four-frame block with a visible difference when one exists."""
    for i, t, _ in issues["Warm"]:
        if t >= 24:
            return records["Warm"][i], t//4*4
    return records["Warm"][0], 24


def still(row, first):
    p = sheet((960, 875))
    p.text(32, 32, "VM 00446   /   VIDEO RECONSTRUCTION", 15, MINT, True)
    p.text(928, 32, caption(row), 15, NOTE, True, "rm")
    p.text(32, 78, "Do the moves and the board survive compression?", 28, TEXT, True)
    p.text(32, 117, "Each command appears above the resulting board. Both models reconstruct recorded frames.", 16, NOTE)
    for j, key in enumerate(("target", *MODELS)):
        mid = 283+256*j
        p.text(mid, 165, NAMES[key], 20, COLORS_BY_KEY[key], True, "mm")
        for k in range(4):
            t = first+k
            y = 192+166*k
            if not j:
                p.text(32, y+42, f"Future +{t-23}", 18, TEXT, True)
                p.text(32, y+73, WORDS[row["actions"][t]], 16, NOTE)
            p.tile(mid-64, y, 128, row["images"][key][t])
            cmd, pos, board, col, shade = notes(row, key, t)
            p.text(mid, y+147, f"{cmd}  ·  {pos}  ·  {board}", 13, AMBER if AMBER in (col, shade) else NOTE, False, "mm")
    return p


def scene(row, t):
    p = sheet((1280, 720))
    p.text(32, 34, "VM 00446   /   VIDEO RECONSTRUCTION", 17, MINT, True)
    p.text(1248, 34, caption(row), 17, NOTE, True, "rm")
    action = row["actions"][t]
    p.text(32, 82, f"{timing(row, t)}     ·     {WORDS[action]}", 29, TEXT, True)
    p.text(1248, 82, "Both models reconstruct observed frames.", 18, NOTE, False, "rm")
    keys = row["images"]
    width, side = (400, 320) if len(keys) == 3 else (300, 256)
    y = 160 + (320-side)//2
    for j, key in enumerate(keys):
        mid = 40 + width//2 + width*j
        color = COLORS_BY_KEY[key]
        p.text(mid, y-26, NAMES[key], 22, color, True, "mm")
        p.tile(mid-side//2, y, side, row["images"][key][t])
        cmd, pos, board, col, shade = notes(row, key, t)
        peak = max(row["stats"][key]["sums"][t])/64
        p.text(mid, y+side+27, f"{cmd}   ·   Peak {peak:.1f}", 19, col, True, "mm")
        p.text(mid, y+side+59, f"Cursor {pos}    ·    {board}", 17, shade, False, "mm")
    p.box(32, 564, 1216, 1, "#35475b")
    p.text(32, 591, "Actual command sequence", 16, TEXT, True)
    p.text(1248, 591, "Wan receives one extra starting board. The dim threshold is 114.375 out of 255.", 16, NOTE, False, "rm")
    for i, a in enumerate(row["actions"]):
        x = 32+i*38
        c = MINT if i == t else ("#254043" if i >= 24 else "#23303d")
        p.box(x, 614, 33, 36, c, 4)
        p.text(x+17, 632, LETTERS[a], 17, "#102029" if i == t else TEXT, True, "mm")
    if len(row["actions"]) == 32:
        p.text(32, 676, "History    1 – 24", 16, NOTE)
        p.text(944, 676, "Future    +1 – +8", 16, MINT)
    else:
        p.text(220, 633, "Four consecutive moves. The top squares show Up, Down, Left, Right and Click.", 18, NOTE)
    return p


def movie(records, issues):
    # Show the first sequence and, if different, the selected diagnostic sequence.
    selected = [records["Warm"][0]]
    diagnostic, _ = figure_case(records, issues)
    if diagnostic["index"] != 0:
        selected.append(diagnostic)
    for k in ("Clean", "Noisy"):
        selected.append(records[k][4*72+15])
        if issues[k]:
            i, _, _ = issues[k][0]
            if i != selected[-1]["index"]:
                selected.append(records[k][i])
    for row in selected:
        for i in range(len(row["actions"])):
            yield row, i, 2*FPS if i in (0, 24) else FPS


def render(out):
    records, scores, issues = collect(out)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    (out/"comparison.html").write_text(dashboard(records, scores, issues))
    save_chart(still(*figure_case(records, issues)).image, out/"images/accuracy.png")
    video(out, ((scene(row, i), count) for row, i, count in movie(records, issues)))
    print("Clip counts", scores, "First errors", issues, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(parser.parse_args().out)
