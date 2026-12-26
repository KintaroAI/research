"""Task 00473. Track individual Discs through four frozen Wan reconstructions."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_media import NOTE, TEXT, save_chart, sheet
import cross_discs as discs
from cursor_media import FPS, png
from eight_media import MINT
from priming_audit import require
from wancursor_media import ROSE
from wanmiddle_media import COLORS, KEYS, SIZES, TITLES, VIDEO, movie, page
from wanscale_media import check_pooled


NAMES = ("Food 1", "Food 2", "Poison 1", "Poison 2")
SOURCES = ("clean", *SIZES)
OFFSET = 24
LENGTH = 32
PER_GROUP = 4


def tracking(frames, indices):
    """Recover the exact time and identity of every disc in these four open recordings."""
    positions = np.empty((len(indices), LENGTH, 4, 2), np.float64)
    episodes = np.empty(len(indices), np.int64)
    origin = np.empty_like(episodes)
    group, local = np.divmod(indices, discs.PER_RECORDING)
    require(((0 <= group) & (group < len(discs.OPEN))).all(), "Not an open row")
    for j, seed in enumerate(discs.OPEN):
        ids = np.flatnonzero(group == j)
        exam, e, s = discs._recording(seed)
        eps, start = e[local[ids]], s[local[ids]]
        episodes[ids], origin[ids] = eps, start
        ticks = start[:, None]+np.arange(-24, 9)
        np.testing.assert_array_equal(exam.frames[eps[:, None], ticks], frames[ids])
        pos, ok, kinds = exam.positions(np.repeat(eps, LENGTH), ticks[:, 1:].ravel())
        order = [slot for name in discs.KINDS for slot, k in enumerate(kinds) if k == name]
        require(len(order) == 4 and ok[order].all(), "Unknown disc track")
        positions[ids] = pos[order].transpose(1, 0, 2).reshape(-1, LENGTH, 4, 2)
    return dict(group=group, episodes=episodes, origin=origin, positions=positions)


def metrics(scores, key):
    pairs = scores["pairs"]
    energy = scores["contrast"]
    edge = scores[key+"_edge_sse"]
    return dict(edge=np.sqrt(edge/(2*pairs)), contrast=100*scores[key+"_aligned"]/energy,
                motion=np.sqrt(scores[key+"_motion_sse"]/4096),
                found=scores[key+"_found"], shifts=scores[key+"_shifts"])


def verify(data, report):
    """The clean input has its own localization ceiling. Recount all four objects."""
    eligible = data["eligible"]
    for key in (*SOURCES, "copy"):
        tr = data[key]
        found, shifts = tr["found"], tr["shifts"]
        d2 = (shifts.astype(np.int32)**2).sum(-1)
        centered = found & eligible & (d2 == 0)
        held = found & eligible & (d2 <= 4)
        group = report[key]["tail"]
        for name, span in (("food", slice(0, 2)), ("poison", slice(2, 4))):
            row = group[name]
            require(int(eligible[..., span].sum()) == row["n"] and int(held[..., span].sum()) == row["hits"]
                    and int(centered[..., span].sum()) == row["exact"], "Unmatched object counts")
        require(int(((~eligible | held).all((1, 2)) & eligible.any((1, 2))).sum()) == group["all_held"],
                "Unmatched hold count")
        require(int(((~eligible | centered).all((1, 2)) & eligible.any((1, 2))).sum()) == group["all_exact"],
                "Unmatched exact clip count")
        for field in ("edge", "contrast", "motion"):
            require(np.isfinite(tr[field]).all(), "Unavailable frame scores")


def read(out):
    with np.load(out/"source.npz", allow_pickle=False) as f:
        frames, indices = f["frames"], f["indices"]
    require(frames.shape == (180, 33, 64, 64), "Wrong Discs collection")
    data = tracking(frames, indices)
    native = {"original": frames[:, 1:]}
    for k in SIZES:
        a = np.load(out/f"native_{k}.npy", mmap_mode="r", allow_pickle=False)
        require(a.shape == (180, LENGTH, int(k), int(k)) and a.dtype == np.uint8, "Missing native images")
        native[k] = a
    with np.load(out/"scores.npz", allow_pickle=False) as f:
        scores = dict(f)
    pooled = {k: scores[src+"_pooled"] for k, src in zip(KEYS, SOURCES, strict=True)}
    data.update({k: metrics(scores, k) for k in (*SOURCES, "copy")})
    data["eligible"] = scores["eligible"]
    for k in KEYS[:2]:
        np.testing.assert_array_equal(native[k], pooled[k])
    report = json.loads((out/"summary.json").read_text())
    verify(data, report)
    return native, pooled, data, report


def status(tr, i, t, slot):
    """Return exact, close, displaced and undetected as separate categories."""
    if not tr["found"][i, t, slot]:
        return "Miss"
    x, y = map(int, tr["shifts"][i, t, slot])
    if x == y == 0:
        return "Centered"
    return "Within 2 px" if x*x+y*y <= 4 else "Outside 2 px"


def examples(data):
    """Take the first occurrence of each diagnostic, keeping the same source for all sizes."""
    out = {}
    eligible = data["eligible"]
    exact, held = {}, {}
    for k in SOURCES:
        d2 = (data[k]["shifts"].astype(np.int32)**2).sum(-1)
        exact[k] = data[k]["found"] & (d2 == 0)
        held[k] = data[k]["found"] & (d2 <= 4)
    xy = data["positions"][:, OFFSET:]
    crossing = ((xy < 4) | (xy >= 60)).any(-1)
    for name, mask in (("Clean read error", ~exact["clean"]), ("256 restores center", ~exact["64"] & exact["256"]),
                       ("64 loses disc", ~held["64"]), ("256 read error", ~exact["256"]), ("Wraparound", crossing)):
        ids = np.argwhere(eligible & mask)
        if len(ids):
            i, t, slot = map(int, ids[0])
            out[name] = (i, t+OFFSET, slot)
    return out


def gallery(data, cases, count=PER_GROUP):
    """Sample each recording in ID order and retain all named cases and movie clips."""
    result = []
    for j in range(len(discs.OPEN)):
        indices = set(map(int, np.flatnonzero(data["group"] == j)))
        if not indices:
            continue
        named = sorted({min(indices)} | (indices & {i for i, _, _ in cases.values()}))
        rest = sorted(indices-set(named))
        result.extend(named)
        n = max(0, min(len(indices), count)-len(named))
        result.extend(rest[int(k)] for k in np.linspace(0, len(rest)-1, n).round())
    return sorted(result)


def record(native, pooled, data, i):
    row = dict(id=i+1, seed=discs.OPEN[int(data["group"][i])], episode=int(data["episodes"][i]),
               origin=int(data["origin"][i]), positions=data["positions"][i].tolist(),
               eligible=data["eligible"][i].tolist())
    for key in SOURCES:
        row[key] = {name: array[i].tolist() for name, array in data[key].items()}
    row["pooled"] = png(np.stack([pooled[k][i] for k in KEYS]).reshape(-1, 64))
    for k in SIZES[1:]:
        check_pooled(native[k][i], pooled[k][i])
        row["native"+k] = png(native[k][i].reshape(-1, int(k)))
    return row


def dashboard(native, pooled, data, report):
    cases = examples(data)
    records = [record(native, pooled, data, i) for i in gallery(data, cases)]
    payload = dict(rows=records, report=report, examples=cases, names=NAMES, titles=TITLES, keys=SOURCES)
    return page(Path(__file__).with_suffix(".html"), payload)


def crop(image, pos):
    """Wrap across the toroidal boundary. Show 24 × 24 board pixels at the actual resolution."""
    size = image.shape[0]
    f = size//64
    x, y = np.floor(pos).astype(int)-12
    span = np.arange(24*f)
    return image[(span[:, None]+y*f) % size, (span+x*f) % size]


def still(native, pooled, data, report):
    p = sheet((960, 922))
    p.text(30, 30, "VM 00458    /    WAN 2.1", 15, MINT, True)
    p.text(930, 30, "180 matched clips", 15, NOTE, True, "rm")
    p.text(30, 74, "What survives when the discs move?", 28, TEXT, True)
    p.text(30, 110, "Final eight frames per clip. The reader checks movement, edges and disc centers on the 64 × 64 grid.", 15, NOTE)
    fields = (("Edge RMSE", lambda q: f'{q["edge_rmse"]:.2f}'),
              ("Edge contrast", lambda q: f'{q["contrast_pct"]:.1f}%'),
              ("Motion RMSE", lambda q: f'{q["motion_rmse"]:.2f}'),
              ("Food within 2 px", lambda q: f'{q["food"]["hits"]:,}'),
              ("Poison within 2 px", lambda q: f'{q["poison"]["hits"]:,}'),
              ("All four centered¹", lambda q: str(q["all_exact"])))
    for j, (key, label) in enumerate(zip(SOURCES, ("Clean", *SIZES), strict=True)):
        x = 359+131*j
        p.text(x, 151, label if not j else label+" px", 16, COLORS[j], True, "mm")
        for m, (name, value) in enumerate(fields):
            y = 183+29*m
            if not j:
                p.text(30, y, name, 15, NOTE, True)
            p.text(x, y, value(report[key]["tail"]), 16, COLORS[j], True, "mm")
    p.text(30, 368, "¹ Clips with every disc centered in every scored frame. Each kind has 2,880 positions across the clips.", 14, NOTE)
    p.box(30, 395, 900, 1, "#364a5a")
    i, t, slot = 0, OFFSET, 2
    p.text(30, 432, f"Clip 1    ·    Frame {t+1}    ·    {NAMES[slot]}", 17, TEXT, True)
    p.text(930, 432, "64 × 64 readout", 15, NOTE, True, "rm")
    for j, key in enumerate(KEYS):
        center = 120+180*j
        p.text(center, 477, TITLES[j], 16, COLORS[j], True, "mm")
        p.tile(center-64, 502, 128, pooled[key][i, t])
        p.text(center, 655, status(data[SOURCES[j]], i, t-OFFSET, slot), 15, COLORS[j], True, "mm")
        p.tile(center-72, 686, 144, crop(native[key][i, t], data["positions"][i, t, slot]))
    p.text(30, 873, "Bottom row    ·    Native pixels around the same disc. The crop continues across the board boundary.", 15, NOTE)
    return p


def story(data):
    """Follow one different disc in each recording for every frame, with a slower scored tail."""
    for j, slot in enumerate((2, 0, 3, 1)):
        i = int(np.flatnonzero(data["group"] == j)[0])
        for t in range(LENGTH):
            yield i, t, slot, 2*FPS if t in (0, OFFSET) else 6 if t > OFFSET else 3


def scene(native, data, i, t, slot):
    p = sheet(VIDEO)
    seed = discs.OPEN[int(data["group"][i])]
    p.text(42, 39, "VM 00458    /    FROZEN WAN 2.1", 18, MINT, True)
    p.text(1494, 39, f"Recording {seed}    ·    Clip {i+1}    ·    Frame {t+1} / 32", 18, NOTE, True, "rm")
    p.text(42, 104, "Follow "+NAMES[slot], 31, TEXT, True)
    p.text(1494, 104, f"Scored frame {t-OFFSET+1} / 8" if t >= OFFSET else "Context", 21, MINT, True, "rm")
    for j, key in enumerate(KEYS):
        x, tint = 44+298*j, COLORS[j]
        image = native[key][i, t]
        p.text(x+128, 182, TITLES[j], 20, tint, True, "mm")
        p.tile(x, 217, 256, image)
        if t >= OFFSET:
            label = status(data[SOURCES[j]], i, t-OFFSET, slot)
        else:
            label = "Edge RMSE   "+f'{data[SOURCES[j]]["edge"][i,t]:.2f}'
        p.text(x+128, 514, label, 18, ROSE if label in ("Miss", "Outside 2 px") else tint, True, "mm")
        p.tile(x+56, 561, 144, crop(image, data["positions"][i, t, slot]))
    p.text(42, 787, "Native pixels    ·    Close-ups follow the true center. Scores use the 64 × 64 readout. Food is solid and poison is checkered.", 18, NOTE)
    return p


def render(out):
    native, pooled, data, report = read(out)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    save_chart(still(native, pooled, data, report).image, out/"images/accuracy.png")
    (out/"comparison.html").write_text(dashboard(native, pooled, data, report))
    movie(out, ((scene(native, data, i, t, slot), dt) for i, t, slot, dt in story(data)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    render(**vars(parser.parse_args()))
