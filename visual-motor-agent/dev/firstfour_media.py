"""Task 00381. Distinguish earlier confirmation, retained weights and next-entry accuracy."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from draws_media import BAD, FPS, GOOD, INK, NOTE, PALE, Page
import sevenback_media as S
from suffix_media import panel
from synapse_media import save
from trace_train import original
from veto_eval import fingerprint
from veto_media import title

BLUE = "#375e9b"
ARMS = ("One", "First")
LIVE, SAVED = S.MODES


def short_visits(visits, length):
    rows = [v for v in visits if v["length"] == length and v["writer"] is not None]
    if len(rows) != len(S.VISIT) or {v["world"] for v in rows} != set(S.VISIT):
        raise ValueError("Need one visit for each of five adjustable worlds")
    return rows


def next_entry(visits, v):
    return next(r["start"] for r in visits if r["start"] >= v["end"] and r["world"] == v["world"])


def readings(rows, v, back):
    """Measure this specialist directly, independent of changes to a paired rule."""
    key = "paddle" if v["world"] == "Breakout" else v["world"]
    points = ((v["start"], SAVED), (v["end"], LIVE), (v["end"], SAVED), (back, SAVED))
    return np.array([S.measure(rows[point], key) for point in points])


def changes(results):
    gain = results[:, :, 3] - results[:, :, 0]
    return gain, gain[1] - gain[0]


def probes(tape, name, visits, run, d, base):
    folder = tape/name
    movies = []
    with np.load(folder/"selection.npz") as f:
        choices = {w: f[w+"_route"] for w in S.VISIT}
        run.saved = f["incorporated"]
    for i, v in enumerate(visits):
        w = v["world"]
        example = d.examples[w]
        back = next_entry(run.visits, v)
        confirmed = []
        clips = []
        for tick, mode in ((v["start"], SAVED), (v["end"], LIVE), (v["end"], SAVED), (back, SAVED)):
            slot = choices[w][S.TICKS.index(tick), example.row]
            prefix = "slow_" if mode == SAVED else ""
            with np.load(folder/f"{prefix}{tick}.npz") as state:
                values = state["values"][slot] if slot != 5 else base[state["indices"]]
                if mode == SAVED:
                    confirmed.append(state["values"][v["writer"]])
            with np.load(tape/"forecasts"/f"{w}_{fingerprint(values)}.npz") as f:
                clips.append(f["sample"][example.index])
        np.testing.assert_array_equal(clips[1][example.horizon-1], run.samples[i][1])
        run.survived.append(not np.array_equal(confirmed[0], confirmed[1])
                            and np.array_equal(confirmed[1], confirmed[2]))
        movies.append(clips)
    return movies


def read(out, vision, discs, sevenback):
    info = json.loads((vision/"vision.json").read_text())
    if (info["model"]["size"], info["cell"]) != (64, 16):
        raise ValueError("Unexpected input dimensions")
    with np.load(sevenback/"stream.npz") as f:
        stream = S.timeline(f["order"], f["lengths"])
    d = SimpleNamespace(number=366, examples={}, runs=[],
                        visits=[v for v in stream if v.length == 96 and v.world in S.VISIT],
                        frames=np.load(sevenback/"frames.npy", mmap_mode="r")[31:])
    sources = dict(D=S.cross_data.exam("D"), E=S.competition_inputs.exam(),
                   F=S.nearby_inputs.exam(), G=S.seventh_inputs.exam())
    # Archive rows 384 and 0 are the age-three board and the first court history.
    for w, source in sources.items():
        d.examples[w] = SimpleNamespace(row=384, index=1, horizon=7,
                                        last=S.cross_data.render(source["history"][3, 0, -1]),
                                        future=S.cross_data.render(source["future"][3, 0]))
    exam, episodes, starts = S.fourth_eval.recording(1001)
    frames = exam.frames[episodes[0], starts[0]+np.arange(9)]
    d.examples["Breakout"] = SimpleNamespace(row=0, index=0, horizon=8, last=frames[0], future=frames[1:])
    state, _ = original(discs, 960000)
    base = state["weights"].numpy()
    for name, tape in zip(ARMS, (sevenback, out), strict=True):
        r = S.arm(tape, name, d, base)
        r.visits = json.loads((tape/"visits.json").read_text())[name]
        for a, b in zip(stream, r.visits, strict=True):
            if any(getattr(a, k) != b[k] for k in ("world", "start", "end", "length")):
                raise ValueError("Visit is inconsistent with stream")
        r.short = short_visits(r.visits, 96)
        r.survived = []
        r.clips = probes(tape, name, r.short, r, d, base)
        r.points = [readings(r.rows, v, next_entry(r.visits, v)) for v in r.short]
        d.runs.append(r)
    d.gain, d.benefit = changes(np.array([r.points for r in d.runs]))
    return d


def count(r, length):
    return sum(v["retained_by_exit"] > 0 for v in short_visits(r.visits, length))


def overview(d):
    p = Page()
    title(p, d, "CONFIRMATION", "Seven worlds    ·    48,000 ticks", "How much can a short visit leave behind?")
    p.text(28, 108, "Both policies wait for 32 more updates by the same specialist before saving a block.", 16, NOTE)
    for i, (n, name, color) in enumerate(zip((32, 4), ARMS, (BLUE, GOOD), strict=True)):
        y = 172+71*i
        p.text(28, y, name, 20, color, True)
        x = 141+n*10
        p.box(141, y-18, x, y+18, color)
        p.text((x+141)/2, y, str(n), 16, "white", True, "mm")
        p.box(x, y-18, x+320, y+18, PALE)
        p.text(x+160, y, "32 more updates", 15, NOTE, True, "mm")
        p.text(x+335, y, f"Save at {n+32}", 16, color, True)
    p.text(28, 298, "One starts with 32 updates. First starts with four. Both use blocks of 32 thereafter.", 16, NOTE)
    p.text(28, 353, "Visits with work saved by exit", 20, INK, True)
    p.text(932, 354, "One visit per adjustable world at each length", 15, NOTE, False, "rm")
    for i, (name, r, color) in enumerate(zip(ARMS, d.runs, (BLUE, GOOD), strict=True)):
        x = 28+i*458
        p.box(x, 384, x+446, 524, PALE)
        p.text(x+18, 408, name, 19, color, True)
        for j, length in enumerate((64, 96)):
            y = 451+42*j
            p.text(x+18, y, f"{length} ticks", 16, INK, True)
            n = count(r, length)
            for k in range(5):
                left = x+134+41*k
                p.box(left, y-10, left+34, y+10, color if k < n else "#cdd8e4")
            p.text(x+418, y, f"{n} of 5", 16, color, True, "rm")
    p.text(28, 562, "Saving work records a weight update. The next test measures prediction accuracy on return.", 15, NOTE)
    return p


def table(d):
    p = Page()
    title(p, d, "AFTER 96 TICKS", "Individual open scores    ·    %", "Does the change help on the next visit?")
    p.text(28, 108, "Scores are for First. The right column gives the change for One. Only the live exit includes tentative updates.", 15, NOTE)
    xs = (32, 195, 302, 415, 532, 655, 766, 879)
    labels = ("World", "Saved at", "Before", "Live exit", "Saved exit", "Return", "First Δ", "One Δ")
    for x, label in zip(xs, labels, strict=True):
        p.text(x, 153, label, 15, NOTE, True, "lm" if x == 32 else "mm")
    first = d.runs[1]
    for i, v in enumerate(first.short):
        y = 193+i*42
        if i%2 == 0:
            p.box(28, y-19, 932, y+19, PALE)
        p.text(32, y, v["world"], 16, INK, True)
        p.text(xs[1], y, str(v["first_confirmation"] or "—"), 16, GOOD, True, "mm")
        for x, val in zip(xs[2:6], first.points[i], strict=True):
            p.text(x, y, f"{val:.3f}", 15, INK, anchor="mm")
        for x, gain in zip(xs[6:], d.gain[::-1, i], strict=True):
            p.text(x, y, f"{gain:+.3f}", 15, BAD if gain < 0 else GOOD if gain > 0 else NOTE, True, "mm")
    p.text(28, 416, "Saved at gives the tick of first confirmation within the visit. Return uses confirmed weights at next entry.", 15, NOTE)
    p.text(28, 447, "Δ gives return minus before in points for each policy. Scores measure overall letter accuracy or paddle position.", 14, NOTE)
    p.box(28, 478, 932, 548, PALE)
    for i, (label, value) in enumerate((("Changed weights survived", sum(first.survived)),
                                         ("First beat One on Δ", (d.benefit > 0).sum()),
                                         ("Mean Δ advantage", d.benefit.mean()))):
        x = 46+306*i
        p.text(x, 497, label, 14, NOTE, True)
        p.text(x, 526, f"{value} of 5" if i < 2 else f"{value:+.3f} points", 19, INK, True)
    p.text(28, 575, "The target is a mean advantage of at least one point with improvements in three or more worlds.", 15, NOTE)
    return p


def retention(d):
    p = Page()
    title(p, d, "RETENTION", "Minimum accuracy    ·    %", "Did the faster confirmation put any skill at risk?")
    n = sum(t >= 24000 for t in S.TICKS)
    p.text(28, 106, f"Each minimum covers {n} checks from 24,000 to 48,000 ticks. Orange marks a result below its floor.", 15, NOTE)
    xs = (31, 239, 376, 536, 699, 852)
    headers = ("Measure", "Floor", "One live", "One saved", "First live", "First saved")
    for x, h in zip(xs, headers, strict=True):
        p.text(x, 150, h, 15, NOTE, True, "lm" if x == 31 else "mm")
    for i, (key, label, floor) in enumerate(zip(S.MEASURES, S.LABELS, S.FLOORS, strict=True)):
        y = 184+i*31
        if i%2 == 0:
            p.box(28, y-14, 932, y+14, PALE)
        p.text(31, y, label, 15, INK, True)
        p.text(239, y, str(floor or "—"), 15, NOTE, True, "mm")
        for x, val in zip(xs[2:], (q for r in d.runs for q in S.retention(r, key)), strict=True):
            p.text(x, y, f"{val:.2f}", 15, BAD if floor and val < floor else INK, True, "mm")
    p.text(28, 569, "One ordering of seven familiar worlds. The last three measures have no pass threshold.", 15, NOTE)
    return p


def marked_updates(r, visit, tick):
    """Only expose a saved block once its real confirmation has happened."""
    start = visit["start"]
    window = slice(start, start+tick)
    active = r.writes[window] == visit["writer"]
    saved = np.zeros_like(active)
    first = visit["first_confirmation"]
    if first is not None and tick >= first:
        # In a 96-tick visit there is time for at most the first block.
        saved = active & r.saved[window]
        if saved.sum() != visit["retained_by_exit"]:
            raise ValueError("Saved squares disagree with the exit count")
    return active, saved


def training(d, index, tick):
    p = Page()
    v = d.visits[index]
    title(p, d, "TRAINING", f"Stream visit {v.index+1}    ·    tick {v.start+tick:,}",
          f"{v.world}    /    visit tick {tick} of 96")
    p.text(28, 108, "Each square is a tick. Color marks an update for this specialist. A white center marks a saved update.", 15, NOTE)
    panel(p, 178, 153, 296, d.frames[v.start+tick-1])
    p.text(178, 480, "Training input", 16, NOTE, True, "mm")
    for i, (name, r, color) in enumerate(zip(ARMS, d.runs, (BLUE, GOOD), strict=True)):
        b = r.short[index]
        y = 172+i*187
        updates, saved = marked_updates(r, b, tick)
        p.text(369, y, name, 19, color, True)
        p.text(925, y, f"{updates.sum()} updates     /     {saved.sum()} saved", 16, INK, True, "rm")
        for j in range(96):
            x0, y0 = 370+23.5*(j%24), y+28+23*(j//24)
            shade = "white" if j >= tick else color if updates[j] else "#d3dfe9"
            p.box(x0, y0, x0+18, y0+18, PALE)
            p.box(x0+1, y0+1, x0+17, y0+17, shade)
            if j < tick and saved[j]:
                p.box(x0+5, y0+5, x0+13, y0+13, "white")
    p.text(28, 553, "One needs 64 consecutive writes to save its first block. First needs 36 and then saves the first four.", 15, NOTE)
    return p


def preview(d, index, step):
    p = Page()
    v = d.visits[index]
    example = d.examples[v.world]
    back = next_entry(d.runs[1].visits, d.runs[1].short[index])
    title(p, d, "OPEN FORECAST", f"Exit {v.end:,}    ·    next entry {back:,}",
          f"{v.world}    /    forecast at +{step}")
    p.text(28, 108, "Same test history at three checkpoints for First. Both return predictions use confirmed weights.", 15, NOTE)
    one, first = d.runs
    panels = (example.last, first.clips[index][0][step-1], first.clips[index][1][step-1],
              first.clips[index][3][step-1], one.clips[index][3][step-1], example.future[step-1])
    labels = ("Last input", "First before", "First live exit", "First return", "One return", f"Answer +{step}")
    for j, (image, label, color) in enumerate(zip(panels, labels, (NOTE, GOOD, GOOD, GOOD, BLUE, NOTE), strict=True)):
        x = 98+153*j
        p.text(x, 155, label, 15, color, True, "mm")
        panel(p, x, 174, 136, image)
    for j in range(example.horizon):
        left = 28+j*(904/example.horizon)
        p.box(left, 332, left+904/example.horizon-8, 337, GOOD if j < step else PALE)
    for j, label in enumerate(("Policy", "Before", "Live exit", "Saved exit", "Return", "Change")):
        p.text(91+153*j, 383, label, 15, NOTE, True, "mm")
    for i, (name, r, color) in enumerate(zip(ARMS, d.runs, (BLUE, GOOD), strict=True)):
        y = 425+44*i
        p.text(91, y, name, 17, color, True, "mm")
        for j, value in enumerate(r.points[index]):
            p.text(244+153*j, y, f"{value:.3f}", 16, INK, anchor="mm")
        p.text(856, y, f"{d.gain[i,index]:+.3f}", 17, INK, True, "mm")
    measure = "Paddle position" if v.world == "Breakout" else "Letter accuracy"
    p.text(28, 532, f"{measure} over the full open test at +{example.horizon}, in %. Change is return minus before in points.", 15, NOTE)
    p.text(28, 567, "The images show one example. Small weight changes may be hard to see in a single forecast.", 15, NOTE)
    return p


def scenes(d, pages):
    yield pages[0], 7*FPS
    for i, v in enumerate(d.visits):
        for tick in (*range(4, 89, 4), *range(89, 97)):
            yield training(d, i, tick), 2 if tick < 96 else 14
        horizon = d.examples[v.world].horizon
        for step in range(1, horizon+1):
            yield preview(d, i, step), 5 if step < horizon else 72-5*(horizon-1)
    yield pages[1], 9*FPS
    yield pages[2], 7*FPS


def render(out, vision, discs, sevenback):
    d = read(out, vision, discs, sevenback)
    pages = overview(d), table(d), retention(d)
    save(out, pages, scenes(d, pages))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "sevenback"):
        parser.add_argument("--"+name, type=Path, required=True)
    render(**vars(parser.parse_args()))
