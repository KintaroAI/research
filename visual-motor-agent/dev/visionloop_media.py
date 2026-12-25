"""Task 00453. Inspect pixel changes and object errors through a thousand passes."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import (COLORS, COMMANDS, GROUPS, N, NOTE, TEXT, atlas, center, position,
                               save_chart, selection, sheet, subset)
from boardvision_scores import templates, tiles
from cursor_media import FPS, png
from cursortemp_media import video
from priming_audit import require
from ratecontrol_check import manifest, verified

PARENT = "8bcea6dd1060d8249c0a2faf84ef6cd4fde446d6223fe54c57e84d3bf9b5ae02"
SIGMAS = (0, 50)
PASSES = (1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 999, 1000)


def failure(exact, saved=PASSES):
    """Prefer final loss of a previously intact board, then a temporary error, then a first-pass miss."""
    for k in (saved[-1], *saved[1:-1]):
        ids = np.flatnonzero(exact[0] & ~exact[k-1])
        if len(ids):
            return int(ids[0]), k
    ids = np.flatnonzero(~exact[0])
    if len(ids):
        return int(ids[0]), 1


def mismatch(target, output):
    """Find an actual mismatched or ambiguous tile, including hallucinatory extra objects."""
    book = templates()
    observed = tiles(np.stack([target, output])).astype(np.int32)
    scores = (book*book).sum(1)-2*(observed @ book.T)
    gold, decoded = scores.argmin(-1)
    tied = (scores[1] == scores[1].min(-1, keepdims=True)).sum(-1) > 1
    wrong = np.argwhere((gold != decoded) | tied)
    require(len(wrong), "No wrong tile on the selected clip")
    t, cell = map(int, wrong[0])
    x, y = center(cell)
    return t, (x-8, min(48, y-8))


def collect(out, parent):
    files = manifest(parent, PARENT)
    with np.load(verified(parent, files, "samples.npz"), allow_pickle=False) as f:
        starts, groups, actions = f["starts"], f["group"], f["actions"]
    rows = selection(starts, groups, actions)
    layouts = [r["index"] for r in rows]
    stats, cases = {}, []
    for sigma in SIGMAS:
        with np.load(out/f"trace_{sigma}.npz", allow_pickle=False) as trace:
            exact = trace["exact_frames"] == 4
            require(exact.shape == (1000, 2*N), "Wrong number of clips")
        stats[sigma] = exact
        missed = failure(exact)
        if missed:
            i, k = missed
            if i % N not in layouts:
                q = i % N
                layouts.append(q)
                rows.append(dict(index=q, start=starts[q].tolist(), group=groups[q].decode(),
                                 action=actions[q+N].decode()))
            cases.append((i, sigma, k))
    ids = np.array(layouts+[i+N for i in layouts])
    with np.load(parent/"samples.npz", allow_pickle=False) as f:
        data = {k: subset(f[k], ids) for k in ("target", "input_0", "input_50")}
    require(np.array_equal(data["target"], data["input_0"]), "Incorrect original")
    summaries, examples = {}, []
    for sigma, exact in stats.items():
        with np.load(verified(parent, files, f"recon/Denoise_20000_{sigma}.npz"), allow_pickle=False) as src:
            first = src["frames"]
        for k in PASSES:
            with np.load(out/"frames"/f"{sigma}_{k}.npz", allow_pickle=False) as f:
                frames = f["frames"]
            if k == 1:
                np.testing.assert_array_equal(first, frames)
            data[f"{sigma}_{k}"] = subset(frames, ids)
        lost = ~exact[:, ids]
        summaries[sigma] = dict(totals=exact.sum(1).tolist(), errors=lost.sum(0).tolist(),
                                first=np.where(lost.any(0), lost.argmax(0)+1, 0).tolist(),
                                exact=exact[np.array(PASSES)-1][:, ids].T.tolist())
    for original, sigma, k in cases:
        i = int(np.flatnonzero(ids == original)[0])
        t, xy = mismatch(data["target"][i], data[f"{sigma}_{k}"][i])
        examples.append(dict(i=i, sigma=sigma, k=k, t=t, xy=xy))
    return rows, data, summaries, examples


def dashboard(out, rows, data, summaries, examples):
    payload = dict(rows=rows, labels=["Original", "Input", "Pass 1", "Selected", "Pass 1,000"], colors=COLORS,
                   groups=GROUPS, commands=COMMANDS, ticks=PASSES, sigmas=SIGMAS, stats=summaries,
                   examples=examples, tiles={k: png(atlas(v)) for k, v in data.items()})
    # Share the native-pixel crop, lighting controls and atlas reader with the original comparison.
    root = Path(__file__)
    base = root.with_name("boardvision_media.html").read_text()
    html = root.with_suffix(".html").read_text()
    for tag, begin, end in (("STYLE", "<style>", "</style>"),
                            ("CONTROLS", '<div class="controls">', '<details class="box">'),
                            ("READER", "const pressed=", "function updateErrors()"),
                            ("CROP", '$("objects").onclick=', "choose(0);")):
        a = base.index(begin)
        require(html.count("__"+tag+"__") == 1, "Missing shared viewer component")
        html = html.replace("__"+tag+"__", base[a:base.index(end, a)])
    html = html.replace("Training updates", "Selected pass").replace("Noise σ · gray levels", "Initial noise σ")
    html = html.replace('<button id="play">Play</button>', '<button id="play">Play passes</button>')
    (out/"comparison.html").write_text(html.replace("__PAYLOAD__", json.dumps(payload, separators=(",", ":"))))


def example(rows, i, sigma, t=0):
    return dict(i=i, sigma=sigma, t=t, k=10, xy=position(rows[i % len(rows)]["start"]))


def strip(p, data, sample, k, y, side):
    i, sigma, t, (x, top) = (sample[key] for key in ("i", "sigma", "t", "xy"))
    step = (p.image.width-40)//5
    keys = ("target", f"input_{sigma}", f"{sigma}_1", f"{sigma}_{k}", f"{sigma}_1000")
    labels = ("Original", "Input", "Pass 1", f"Pass {k:,}", "Pass 1,000")
    for j, (key, label, color) in enumerate(zip(keys, labels, COLORS, strict=True)):
        mid = 20+step*j+step//2
        left = mid-side//2
        board = data[key][i, t]
        p.text(mid, y-25, label, 18 if side == 128 else 20, color, True, "mm")
        p.tile(left, y, side, board)
        p.tile(left, y+side+42, side, board[top:top+16, x:x+16])
    delta = np.abs(data[keys[3]][i,t].astype(int)-data["target"][i,t])
    error = delta[top:top+16, x:x+16].mean()
    p.text(p.image.width//2, y+side+21, f"Same area enlarged 4×    /    Pass {k:,} mean crop error    {error:.2f} of 255", 15, NOTE, False, "mm")


def label(rows, sample):
    i = sample["i"]
    row = rows[i % len(rows)]
    key = row["action"] if i >= len(rows) else "?"
    return f'{GROUPS[row["group"]]}   ·   {COMMANDS[key]}   ·   Frame {sample["t"]+1}   ·   σ {sample["sigma"]}'


def still(rows, data, examples):
    p = sheet((960, 960))
    p.text(35, 31, "VM 00438    /    BOARD VISION", 15, COLORS[-1], True)
    p.text(925, 31, "Denoise    /    Frozen after 20,000 updates", 15, NOTE, True, "rm")
    p.text(35, 75, "What changes after 1,000 passes?", 30, TEXT, True)
    p.text(35, 116, "Each pass reconstructs the previous output. Noise affects the initial input only. No moves are executed.", 16, NOTE)
    second = examples[0] if examples else example(rows, 10, 50)
    for j, item in enumerate((example(rows, len(rows)+1, 0), second)):
        y = 220+420*j
        p.text(35, y-62, label(rows, item), 17, TEXT, True)
        if j and examples:
            p.text(925, y-62, f'Object error at pass {item["k"]:,}', 16, COLORS[1], True, "rm")
        strip(p, data, item, item["k"] if item["k"] not in (1, 1000) else 10, y, 128)
    return p


def sequence(rows, data, summaries, examples):
    chosen = [example(rows, len(rows)+1, 0), example(rows, 7, 50), *examples]
    for sample in chosen:
        i, sigma = sample["i"], sample["sigma"]
        stats = summaries[sigma]
        for j, k in enumerate(PASSES):
            p = sheet((1280, 720))
            p.text(40, 35, "VM 00438    /    FROZEN BOARD VISION", 18, COLORS[-1], True)
            p.text(1240, 35, "Object error example" if sample in examples else "Selected example", 18, NOTE, True, "rm")
            p.text(40, 88, label(rows, sample), 26, TEXT, True)
            p.text(1240, 88, f"Selected pass   {k:,}", 24, COLORS[3], True, "rm")
            strip(p, data, sample, k, 165, 192)
            good = stats["exact"][i][j]
            p.text(40, 635, "Objects correct in all four frames" if good else "Object error in at least one frame",
                   19, COLORS[-1] if good else COLORS[1], True)
            p.text(1240, 635, f'{stats["totals"][k-1]:,} / 1,224 clips with correct objects at this pass', 19, TEXT, True, "rm")
            p.text(40, 682, "Only the selected pass advances. The same four-frame clip is repeatedly reconstructed without new noise or moves.", 17, NOTE)
            yield p, FPS*(3 if k in (1, 1000, sample["k"]) else 1)


def render(out, parent):
    args = collect(out, parent)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    dashboard(out, *args)
    save_chart(still(args[0], args[1], args[3]).image, out/"images/accuracy.png")
    video(out, sequence(*args))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "parent"):
        parser.add_argument("--"+arg, type=Path, required=True)
    render(**vars(parser.parse_args()))
