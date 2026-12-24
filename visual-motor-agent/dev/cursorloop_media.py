"""Task 00435. Replay decisions during learning separately from the unassisted tests."""
import argparse
import base64
import json
from pathlib import Path
import zlib

import imageio_ffmpeg
import numpy as np

from command_media import page
import cursor_media as cm
from cursor_media import INK, MINT, NOTE, PINE, RUST, BLUE, PEACH, PALE
from cursor_world import COMMANDS, move, teacher
from cursorloop_scores import ARMS, SOURCE, TICKS
from deepgrowth_media import packed
from deepgrowth_scores import identical
from priming_audit import require
from ratecontrol_check import manifest, verified
from selfplay_media import records, signals
import square_world as world


START, EVENT, END = 50000, 54274, 56000
COLORS = (BLUE, PINE)
DESCRIPTIONS = {
    "Normal": "Continue at the original learning rate of 0.00003.",
    "Frozen": "Keep the 50k weights fixed.",
    "Slow": "Learn at one tenth of the original rate.",
    "Mask": "Omit the command pixels from direct pixel loss. Keep the full denominator and latent loss.",
    "Hold": "Freeze immediately before update 54,274.",
    "Skip": "Omit update 54,274 only. Continue from the same optimizer state.",
    "Try": "Inhibit commands already used on this board during the episode.",
    "Rest": "Skip the update when the outcome board has already appeared in the episode.",
    "Both": "Inhibit used commands and skip updates on repeated boards.",
    "Stuck": "Play with the failed 100k weights frozen.",
    "Escape": "Use the same failed 100k weights and inhibit used commands.",
}


class Episode:
    """Track only actions already taken. A list can be cleared before a new decision."""
    def __init__(self, number):
        self.number = number
        self.origin = None
        self.tried = {}
        self.leg = 1
        self.step = 0
        self.turn = 0

    def remember(self, before, action):
        if self.origin is None:
            self.origin = tuple(map(int, before))
        tried = self.tried.setdefault(before, set())
        if len(tried) == 5:
            tried.clear()
        if action in COMMANDS:
            tried.add(action)
        self.step += 1
        self.turn += 1
        if before[0] == before[1] and action == "C":
            self.leg += 1
            self.turn = 0

    def inhibited(self, before):
        used = self.tried.get(before, set())
        return "" if len(used) == 5 else "".join(k for k in COMMANDS if k in used)


def resume(parent):
    """Inherit any unfinished episode, including visits before decision 50,001."""
    resets = np.flatnonzero(parent["reset"][:START])
    state = Episode(len(resets))
    for i in range(int(resets[-1]), START):
        state.remember(tuple(parent["before"][i]), parent["actions"][i].decode())
    return state


def select(proposal, means, blocked):
    if proposal not in blocked:
        return proposal
    return max((c for c in COMMANDS if c not in blocked), key=lambda c: means[COMMANDS.index(c)])


def live_rows(data, arm, episode):
    actual, totals = signals(data["squares"], "Raw")
    np.testing.assert_array_equal(actual, data["proposed"], strict=True)
    require(actual.shape == (END-START,) and data["errors"].shape == (END-START, 3),
            "Incorrect live stream dimensions")
    rows = []
    for i, (pred, act) in enumerate(zip(actual, data["actions"], strict=True)):
        if data["reset"][i]:
            episode = Episode(episode.number+1)
        p, a = pred.decode(), act.decode()
        b = tuple(map(int, data["before"][i]))
        z = tuple(map(int, data["after"][i]))
        blocked = episode.inhibited(b) if arm in ("Try", "Both", "Escape") else ""
        require(a == select(p, totals[i], blocked), "Execution differs from available proposals")
        hit = a == "C" and b[0] == b[1]
        require(z[0] == move(b[0], a) and (z[1] != b[1]) == hit, "Wrong actual transition")
        repeated = z == b or z in episode.tried
        require(bool(data["repeated"][i]) == repeated, "Wrong repeat indicator")
        rows.append(dict(b=b, z=z, p=p, a=a, block=blocked, sums=totals[i].tolist(),
                         episode=int(episode.number), origin=episode.origin or b,
                         step=episode.step+1, leg=episode.leg,
                         turn=episode.turn+1, repeated=repeated, update=bool(data["update"][i]),
                         errors=data["errors"][i].tolist()))
        episode.remember(b, a)
    return rows


def confirm(rows, metrics):
    subset = rows[metrics["start"]-START-1:metrics["end"]-START]
    checks = dict(moves=len(subset), hits=0, overrides=0, moved=0, updates=0, repeated=0,
                  correct_moves=0, correct_proposals=0)
    for r in subset:
        guide = teacher(*r["b"])
        checks["hits"] += r["a"] == "C" and guide == "C"
        checks["overrides"] += r["p"] != r["a"]
        checks["moved"] += r["b"] != r["z"]
        checks["updates"] += r["update"]
        checks["repeated"] += r["repeated"]
        checks["correct_moves"] += r["a"] == guide
        checks["correct_proposals"] += r["p"] == guide
    require(all(metrics[k] == v for k, v in checks.items()), "Live scores differ from recording")


def collect(out, parent):
    summary = json.loads((out/"summary.json").read_text())
    require(summary["number"] == 420 and set(summary["arms"]) == set(ARMS) == set(DESCRIPTIONS),
            "Wrong cursor loop summary")
    files = manifest(parent, SOURCE)
    with np.load(verified(parent, files, "Lit/Live/stream.npz"), allow_pickle=False) as f:
        prefix = {k: f[k][:START] for k in ("before", "actions", "reset")}
    refs = {}
    for t in (START, 100000):
        with np.load(verified(parent, files, f"Lit/Standard/forecasts/{t}.npz"), allow_pickle=False) as f:
            refs[t] = dict(f)
    live, frozen = {}, {}
    for arm in ARMS:
        folder = out/"arms"/arm
        meta = summary["arms"][arm]
        with np.load(folder/"stream.npz", allow_pickle=False) as f:
            rows = live_rows(dict(f), arm, resume(prefix))
        for interval in ("all", "last"):
            confirm(rows, meta["live"][interval])
        live[arm] = rows
        frozen[arm] = {}
        times = TICKS if arm == "Normal" else (END,)
        for t in times:
            with np.load(folder/"forecasts"/f"{t}.npz", allow_pickle=False) as f:
                data = dict(f)
            if t == START or arm in ("Stuck", "Escape"):
                identical(refs[START if t == START else 100000], data)
            frozen[arm][t] = records(data, "Standard", meta["scores"][str(t)], refs[START]["starts"])
    return summary, live, frozen


def stories(live):
    """Precisely specified windows, shared by the video and the viewer."""
    first = next((START+1+i for i, r in enumerate(live["Escape"]) if r["p"] != r["a"]), START+1)
    lo = min(END-13, max(START+1, first-2))
    return [
        ("Skip one update", "Normal", "Skip", EVENT-2, EVENT+10),
        ("Change actions or updates", "Try", "Rest", EVENT-2, EVENT+10),
        ("Combine both rules", "Normal", "Both", EVENT-2, EVENT+10),
        ("Freeze the failed predictor", "Stuck", "Escape", lo, lo+13),
    ]


def dashboard(out, d, live, frozen, lights):
    atlas = world.boards().transpose(1, 2, 0, 3).reshape(36*64, 36*64)
    masks = lights[:, 0].reshape(60, 100, 8, 8).transpose(0, 2, 1, 3).reshape(480, 800)
    playback = {a: {t: [packed(r) for r in rows] for t, rows in tests.items()} for a, tests in frozen.items()}
    source = json.dumps(dict(live=live, frozen=playback), allow_nan=False, separators=(",", ":")).encode()
    archive = base64.b64encode(zlib.compress(source, level=5)).decode("ascii")
    payload = dict(d, order=ARMS, titles=DESCRIPTIONS, groups=cm.GROUPS, ticks=TICKS,
                   atlas=cm.png(atlas), masks=cm.png(masks), stories=stories(live), archive=archive)
    html = Path(__file__).with_suffix(".html").read_text()
    require(html.count("__DATA__") == 1, "Missing viewer data field")
    text = json.dumps(payload, separators=(",", ":"), allow_nan=False)
    (out/"comparison.html").write_text(html.replace("__DATA__", text))


def percent(n, size):
    return f"{100*n/size:.1f}%" if size else "—"


def measured(value):
    return f"{value*1000:.3f}" if value is not None else "—"


def final(d):
    p = page(d, "Can a new move break the loop?", "Final 1,000 decisions   /   Unassisted tests at 56,000")
    p.text(40, 129, "Each rule plays the game live. We then freeze learning and remove all interventions for 180 held starts.", 18, NOTE)
    xs = (47, 218, 334, 454, 586, 723, 857, 986, 1090, 1192)
    for j, label in enumerate(("Method", "Changed", "New", "Overrides", "Updates", "Targets", "Hit rate", "First", "Both", "Match")):
        p.text(xs[j], 178, label, 17, NOTE, True, "mm" if j else "lm")
    for j, a in enumerate(ARMS):
        row = d["arms"][a]
        r, s = row["live"]["last"], row["scores"][str(END)]["held"]
        y = 211+j*35
        p.box(36, y-16, 1209, 32, "white" if j % 2 == 0 else PALE, 6)
        v = (a, percent(r["moved"], r["moves"]), percent(r["novel"], r["moves"]), str(r["overrides"]),
             str(r["updates"]), f'{r["hits"]}/{r["goals"]}', percent(r["hits"], r["goals"]),
             percent(s["hit"], s["n"]), percent(s["second"], s["n"]), percent(s["correct_moves"], s["moves"]))
        for k, value in enumerate(v):
            if k in (6, 7):
                good = (r["goals"] > 0 and r["hits"]*5 >= r["goals"]*4) if k == 6 else s["hit"] >= 144
                p.box(xs[k]-51, y-15, 102, 30, MINT if good else PEACH, 5)
            p.text(xs[k], y, value, 17, PINE if k == 0 else INK, k in (0, 6, 7), "mm" if k else "lm")
    p.text(40, 609, "Live play    /    Changed includes a new target. New counts boards unseen this episode. Targets show hits per attempt.", 17, NOTE)
    p.text(40, 644, "Frozen tests    /    First and Both count targets clicked in order. Match measures all decisions against the teacher.", 17, NOTE)
    p.text(40, 681, "Recovery needs both highlighted rates at 80% or more. Stuck and Escape share the failed 100k weights.", 18, INK, True)
    return p


def timing(d):
    p = page(d, "What changed around decision 54,274?", "Normal continuation   /   Same 50k starting point")
    p.text(40, 130, "The first live departure from the teacher came at 54,274. All fixed tests below ran after the listed decision.", 18, NOTE)
    p.text(40, 177, "Normal on 180 held starts", 20, INK, True)
    p.text(667, 177, "Board prediction in the last 1,000 decisions", 20, INK, True)
    xs = (44, 255, 398, 541)
    for i, col in enumerate(("Decision", "First", "Both", "Match")):
        p.text(xs[i], 217, col, 17, NOTE, True, "mm" if i else "lm")
    for i, t in enumerate(TICKS):
        s = d["arms"]["Normal"]["scores"][str(t)]["held"]
        y = 250+i*29
        p.box(37, y-14, 574, 27, PEACH if t == EVENT else ("white" if i % 2 == 0 else PALE), 5)
        vals = (f"{t:,}", percent(s["hit"], 180), percent(s["second"], 180), percent(s["correct_moves"], s["moves"]))
        for j, text in enumerate(vals):
            p.text(xs[j], y, text, 17, RUST if t == EVENT else INK, t == EVENT, "mm" if j else "lm")
    xs = (670, 851, 996, 1163)
    for i, col in enumerate(("Method", "Changed", "Moving", "Still")):
        p.text(xs[i], 217, col, 17, NOTE, True, "mm" if i else "lm")
    for i, a in enumerate(ARMS):
        r = d["arms"][a]["live"]["last"]
        y = 250+i*29
        p.box(662, y-14, 580, 27, "white" if i % 2 == 0 else PALE, 5)
        vals = (a, percent(r["moved"], r["moves"]), measured(r["moving_mse"]), measured(r["stalled_mse"]))
        for j, text in enumerate(vals):
            p.text(xs[j], y, text, 17, PINE if not j else INK, not j, "mm" if j else "lm")
    p.text(665, 580, "Moving and Still show mean squared error × 1,000", 17, NOTE)
    p.text(665, 608, "on the four outcome frames. A dash means no cases.", 17, NOTE)
    p.text(40, 658, "First and Both measure success within 12 decisions per target. Match covers every decision against the teacher.", 18, NOTE)
    p.text(40, 689, "The snapshots bracket the change. A different command can still lead to a successful path.", 18, NOTE)
    return p


def event(r):
    if r["b"][1] != r["z"][1]:
        return f'Target {r["leg"]} clicked'
    if r["b"] == r["z"]:
        return "Unchanged"
    return "Return visit" if r["repeated"] else "New board"


def status(rows):
    a, b = rows
    start = "Same episode start" if a["origin"] == b["origin"] else "Different episode starts"
    now = "Same board now" if a["b"] == b["b"] else "Different boards now"
    return f"{start}   /   {now}"


def scene(d, live, lights, story, t):
    label, left, right, _, _ = story
    i = t-START-1
    rows = [live[a][i] for a in (left, right)]
    p = page(d, f"Live decision {t:,}", status(rows))
    p.text(40, 131, label, 21, INK, True)
    p.text(1236, 131, "One step at a time. Each run follows its own actions.", 18, NOTE, False, "rm")
    for j, (a, r) in enumerate(zip((left, right), rows, strict=True)):
        x = 335+j*610
        p.box(x-295, 165, 590, 437, "white", 12)
        p.text(x-264, 197, a, 24, COLORS[j], True)
        p.text(x+264, 197, f'Episode {r["episode"]:,}     Target {r["leg"]}     Turn {r["turn"]} of 12',
               16, NOTE, True, "rm")
        feedback = world.signal(*r["b"], r["a"], lights[i])[0]
        for k, (name, frame) in enumerate((("Before", world.draw(*r["b"])), ("Light +1", feedback),
                                           ("After", world.draw(*r["z"])))):
            xx = x-184+k*184
            p.text(xx, 234, name, 17, NOTE, True, "mm")
            p.tile(xx-84, 252, 168, frame)
        changed = r["p"] != r["a"]
        text = f'Proposed {r["p"]}    →    Played {r["a"]}'
        p.text(x-265, 454, text, 20, RUST if changed else INK, True)
        p.text(x+265, 454, event(r), 18, COLORS[j], True, "rm")
        for k, code in enumerate(COMMANDS):
            xx = x-222+111*k
            blocked = code in r["block"]
            selected = r["a"] == code
            p.box(xx-51, 482, 102, 62, PEACH if blocked else (MINT if selected else PALE), 6)
            p.text(xx, 498, code+" ×" if blocked else code, 17, RUST if blocked else INK, True, "mm")
            p.text(xx, 526, f'{r["sums"][k]/256:.2f}', 17, INK, selected, "mm")
        note = "Updated" if r["update"] else "No update"
        p.text(x-264, 573, note, 17, INK, True)
        p.text(x+264, 573, f'Teacher {teacher(*r["b"])}     Board error × 1,000   {measured(r["errors"][2])}',
               16, NOTE, False, "rm")
    p.text(40, 641, "The highest mean brightness proposes a command. A cross marks an inhibited choice. The green cell shows what ran.", 18, NOTE)
    p.text(40, 683, "U, D, L, R and C move up, down, left, right or click. Light +1 is the first feedback frame. The teacher only scores play.", 18, NOTE)
    return p


def sequence(d, live, lights, pages):
    yield pages[0], 15*cm.FPS
    for story in stories(live):
        start, stop = story[3:]
        for t in range(start, stop+1):
            count = 3 if t == start else 2 if t == EVENT else 1
            yield scene(d, live, lights, story, t), count*cm.FPS
    yield pages[1], 18*cm.FPS


def render(out, parent):
    d, live, frozen = collect(out, parent)
    lights = world.lights(END, 43402)[START:]
    pages = timing(d), final(d)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    cm.chart(pages, out/"images/accuracy.png")
    dashboard(out, d, live, frozen, lights)
    writer = imageio_ffmpeg.write_frames(str(out/"videos/forecast.mp4"), cm.SIZE, fps=cm.FPS,
                                        codec="libx264", quality=None, macro_block_size=8,
                                        output_params=["-crf", "14", "-preset", "veryfast", "-threads", "2",
                                                       "-movflags", "+faststart"])
    writer.send(None)
    try:
        for p, count in sequence(d, live, lights, pages):
            frame = p.image.tobytes()
            for _ in range(count):
                writer.send(frame)
    finally:
        writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    render(**vars(parser.parse_args()))
