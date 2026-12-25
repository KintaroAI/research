"""Task 00442. Compare sampling on repeated boards to Trace and Adaptive."""
import argparse
from pathlib import Path

from command_media import page
import cursor_media as cm
from cursor_media import INK, NOTE
from cursorblock_world import END, LIGHT_SEED
from cursorpractice_media import comparison_page
import cursortemp_media as shared
from priming_audit import require
from ratecontrol_check import manifest
import square_world as squares


TEMP = "d3212df40b4ef48d859b98cc55c2085ce15880558ec575afde924fdb0bf3f825"
ARMS = ("Trace", "Adaptive", "Repeat")
PAIR = ("Trace", "Repeat")


def template():
    """Keep the vm-00426 game renderer, probability display and paired test controls."""
    base = shared.template()
    viewer = Path(__file__).with_suffix(".html").read_text()
    for tag, start, stop in (
            ("STYLE", "<style>", "</style>"),
            ("NAV", '<div class="row"><a href="#live">', "<header>"),
            ("CONTROLS", "</header>", '<p class="key">Low and Medium'),
            ("CREDIT", '<p class="key">The board error', '<section id="sampling">'),
            ("GAMES", '<section id="paired">', '  const label=r.t?'),
            ("LIVE", '  const detail=r.t?', '  ["Next collision",'),
            ("PICKERS", '  ["Next collision",', ' const how={Trace:'),
            ("CARDS", ' for(const name of d.names){\n  const a=d.arms[name]', '  changes.push('),
            ("TESTS", ' const compared=[];', ' compare("Trace","Adaptive");'),
            ("END", ' $("loading").hidden=true', '</html>')):
        pos = base.index(start)
        fragment = base[pos:base.index(stop, pos)]
        key = "<!-- "+tag+" -->"
        require(viewer.count(key) == 1, "Missing slot "+tag)
        viewer = viewer.replace(key, fragment)
    require(viewer.count("__DATA__") == 1 and "<!-- " not in viewer and "00426" not in viewer,
            "Unresolved viewer text")
    return viewer


def rate(rows):
    hits = sum(x["hits"] for x in rows)
    return f'{100*hits/sum(x["goals"] for x in rows):.1f}%'


def overview(d):
    p = page(d, "Does sampling only on a repeat help?", "One seed   /   Same starting weights")
    p.text(40, 140, "The cursor must reach the ring and click. A gray block can force a detour. Each success rewards earlier moves.", 18, NOTE)
    descriptions = ("Always picks the highest score after the familiarity penalty.",
                    "Samples on every move. Revisiting a board raises the temperature. A new board lowers it.",
                    "Samples at 0.05 on a familiar board. Returns to the highest score on a new board.")
    for i, (name, text) in enumerate(zip(ARMS, descriptions, strict=True)):
        y = 191+i*41
        shared.marker(p, name, 53, y)
        p.text(72, y, name, 20, shared.COLORS[name], True)
        p.text(210, y, text, 18, INK)
    p.text(40, 346, "Live success per completed attempt", 20, NOTE, True)
    p.text(1225, 346, "Unassisted tests at 100k", 20, NOTE, True, "rm")
    xs = (57, 245, 379, 518, 656, 822, 982, 1154)
    columns = ("Model", "First 50k", "Last 50k", "Last 10k", "Overall", "Obstacle", "Detour", "Empty")
    for i, title in enumerate(columns):
        p.text(xs[i], 390, title, 17, NOTE, True, "mm" if i else "lm")
    for j, name in enumerate(ARMS):
        arm = d["arms"][name]
        runs = arm["live"]["intervals"]
        s = arm["scores"][str(END)]
        values = (name, rate(runs[:5]), rate(runs[5:]), rate(runs[-1:]), rate(runs),
                  f'{s["block"]["hit"]} / 360', f'{s["axial"]["hit"]} / 144', f'{s["held"]["second"]} / 180')
        y = 439+50*j
        p.box(40, y-20, 1200, 41, "#eee7f6" if name == "Repeat" else "white", 7)
        for k, value in enumerate(values):
            p.text(xs[k], y, value, 19, shared.COLORS[name], True, "mm" if k else "lm")
    p.text(40, 601, "The last 10k belong to the second half. Each model made 100,000 decisions.", 18, NOTE)
    p.text(40, 641, "Detours are obstacle games that require leaving a straight path. Empty games require two clicks.", 18, NOTE)
    p.text(40, 681, "The video compares Trace and Repeat. Pick any two models in the interactive viewer.", 18, NOTE)
    return p


def windows(rows):
    """First different draw, then first such draw followed by greedy play on a new board."""
    goals = set()
    for release in (False, True):
        for i, r in enumerate(rows):
            if r["a"] == r["g"]:
                continue
            if release and (i+1 == len(rows) or rows[i+1]["turn"] == 1 or rows[i+1]["t"]):
                continue
            if r["goal"] not in goals:
                goals.add(r["goal"])
                start = i+1-r["turn"]
                stop = next((k for k in range(i+1, len(rows)) if rows[k]["turn"] == 1), len(rows))
                yield start, stop, i
            break


def message(r, previous):
    if r["t"]:
        outcome = "selected a different move." if r["a"] != r["g"] else "kept the greedy move."
        return "This board appeared earlier on this attempt. Repeat sampled at 0.05 and "+outcome
    if r["turn"] == 1:
        return "The first move on every target is greedy for both models. Probabilities above show the chance of each move."
    if previous["t"]:
        return "The last move reached a new board. Repeat switched sampling off immediately."
    return "This board is new on this attempt. Both models pick the highest adjusted score."


def sequence(d, live, frozen, lights, pages):
    yield pages[0], 13*cm.FPS
    rows = live["Repeat"]
    for start, stop, focus in windows(rows):
        print("Repeat decisions", start+1, "to", stop, "changed draw", focus+1, flush=True)
        for i in range(start, stop):
            note = message(rows[i], rows[i-1] if i else None)
            p = shared.live_page(d, live, lights, i, pair=PAIR, message=note)
            yield p, (4 if i == focus else 3 if i in (start, focus+1) else 2)*cm.FPS
    for q in shared.examples(frozen, PAIR):
        for t in (75000, END):
            games = [frozen[a][t]["block"][72+q] for a in PAIR]
            print("Frozen detour", q+1, "at", t, [g["a"] for g in games], flush=True)
            for i in range(max(len(g["a"]) for g in games)):
                p = comparison_page(d, games, i, f"Forced detour after {t:,} decisions",
                                    f"Unassisted test   /   Start {q+1} of 144",
                                    "Sampling is off. Each example is the first final detour solved by one side alone, when available.",
                                    PAIR)
                yield p, (3 if not i else 1)*cm.FPS
    yield pages[1], 12*cm.FPS


def render(out, trace, temp_run):
    archived = {"Adaptive": (temp_run, manifest(temp_run, TEMP))}
    d, live, frozen = shared.collect(out, trace, number=427, arms=ARMS, sources=archived)
    lights = squares.lights(END, LIGHT_SEED)
    pages = overview(d), shared.chart(d, names=ARMS, order=ARMS)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    cm.chart(pages, out/"images/accuracy.png")
    shared.dashboard(out, d, live, frozen, lights, arms=ARMS, pair=PAIR, viewer=template())
    shared.video(out, sequence(d, live, frozen, lights, pages))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "trace", "temp-run"):
        parser.add_argument("--"+flag, type=Path, required=True)
    render(**vars(parser.parse_args()))
