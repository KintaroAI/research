"""Task 00443. Compare lower, constant and higher rates on the actual clicks."""
import argparse
from pathlib import Path

from command_media import page
import cursor_media as cm
from cursor_media import INK, MINT, NOTE
from cursorblock_world import END, LIGHT_SEED
import cursorboost_media as pulse
from cursorpractice_media import comparison_page
from cursorrepeat_media import rate
import cursortemp_media as shared
from cursortrace_media import BOOST, template as trace_template
from priming_audit import require
import square_world as squares

ARMS = ("Constant", "Boost", "Dip")
PAIR = ("Constant", "Dip")


def template():
    """Reuse the common trial and live-board renderer with paired model controls."""
    base = trace_template()
    viewer = Path(__file__).with_suffix(".html").read_text()
    for tag, start, stop in (
            ("STYLE", "<style>", "</style>"),
            ("HEADER", '<p id="loading">', '</header>'),
            ("LIVE", '<section id="live">', '<p class="key">Shortcuts follow'),
            ("CONTROLS", '<div class="cluster controls" id="jump">', '<p class="key">A movement’s weight'),
            ("NOTES", '<p class="key">Hover over a score', '<h2>Which layouts changed?'),
            ("TESTS", '<section id="paired">', '<section id="live">'),
            ("CORE", '<h2>Which layouts changed?', '  const isTrace='),
            ("JUMP", '  $("streams").append(c);', '  ["Next collision",'),
            ("SELECT", '  ["Next collision",', '  for(const [a,b] of [["Constant"'),
            ("COMPARE", ' arm.replaceChildren(new Option(right', ' const how={Constant:'),
            ("CARDS", ' for(const name of d.names){\n  const a=d.arms[name]', ' const compared=[];'),
            ("TABLES", ' const compared=[];', ' compare("Constant","Trace");'),
            ("END", ' $("loading").hidden=true', '</html>')):
        pos = base.index(start)
        fragment = base[pos:base.index(stop, pos)]
        key = "<!-- "+tag+" -->"
        require(viewer.count(key) == 1, "Missing slot "+tag)
        viewer = viewer.replace(key, fragment)
    require(viewer.count("__DATA__") == 1 and "<!-- " not in viewer and "Trace" not in viewer,
            "Unresolved comparison text")
    return viewer


def overview(d):
    p = page(d, "Does learning more slowly on a hit help?", "One seed   /   Same starting weights")
    p.text(40, 141, "All three models start at 0.000003. Each learns from its own move and the actual result on the board.", 19, NOTE)
    p.text(40, 178, "For the click and next three updates, Dip halves the rate and Boost raises it by 50%. A new hit restarts the count.", 19, INK, True)
    for j, (name, description) in enumerate(zip(ARMS, ("Always 0.000003", "0.0000045 on a hit", "0.0000015 on a hit"), strict=True)):
        x = 40 + j*408
        v = d["arms"][name]
        r, e = v["live"]["all"], v["exposure"]
        p.box(x, 217, 384, 166, MINT if name == "Dip" else "white", 10)
        shared.marker(p, name, x+27, 249)
        p.text(x+46, 249, name, 22, shared.COLORS[name], True)
        p.text(x+22, 290, description, 19, INK, True)
        p.text(x+22, 323, f'{END-e["base"]:,} updates away from the base rate', 17, NOTE)
        p.text(x+22, 354, f'{r["hits"]:,} of {r["goals"]:,} targets clicked', 17, NOTE)
    p.text(40, 421, "Live success per completed attempt", 20, NOTE, True)
    p.text(1225, 421, "Unassisted tests at 100k", 20, NOTE, True, "rm")
    xs = (57, 245, 379, 518, 656, 822, 982, 1154)
    for j, title in enumerate(("Model", "First 50k", "Last 50k", "Last 10k", "Overall", "Obstacle", "Detour", "Empty")):
        p.text(xs[j], 462, title, 17, NOTE, True, "mm" if j else "lm")
    for j, name in enumerate(ARMS):
        arm = d["arms"][name]
        runs, s = arm["live"]["intervals"], arm["scores"][str(END)]
        values = (name, rate(runs[:5]), rate(runs[5:]), rate(runs[-1:]), rate(runs),
                  f'{s["block"]["hit"]} / 360', f'{s["axial"]["hit"]} / 144', f'{s["held"]["second"]} / 180')
        y = 505+43*j
        p.box(40, y-19, 1200, 38, MINT if name == "Dip" else "white", 7)
        for k, value in enumerate(values):
            p.text(xs[k], y, value, 19, shared.COLORS[name], True, "mm" if k else "lm")
    p.text(40, 643, "Detours require leaving a straight path. The empty board requires two clicks. The last 10k are part of the second half.", 18, NOTE)
    p.text(40, 681, "The video compares Constant and Dip. Pick any two models in the interactive viewer.", 18, NOTE)
    return p


def windows(live):
    """Show the first reduction through expiry, then the first different command."""
    left, right = (live[name] for name in PAIR)
    require(len(left) == len(right), "Unpaired runs")
    first = next(i for i, r in enumerate(right) if r["pulse"])
    split = next((i for i, r in enumerate(right) if r["a"] != left[i]["a"]), None)
    n = len(right)
    stop = min(n, first+6)
    yield max(0, first-2), stop, first
    if split is not None and split >= stop:
        yield max(stop, split-1), min(n, split+4), split


def sequence(d, live, frozen, lights, pages):
    yield pages[0], 13*cm.FPS
    for lo, hi, focus in windows(live):
        print("Live decisions", lo+1, "through", hi, "highlight", focus+1, flush=True)
        for i in range(lo, hi):
            yield pulse.live_page(d, live, lights, i, PAIR), (3 if i in (lo, focus) else 2)*cm.FPS
    for q in shared.examples(frozen, PAIR):
        for t in (75000, END):
            games = [frozen[a][t]["block"][72+q] for a in PAIR]
            print("Frozen detour", q+1, "at", t, [g["a"] for g in games], flush=True)
            for i in range(max(len(g["a"]) for g in games)):
                p = comparison_page(d, games, i, f"Forced detour after {t:,} decisions",
                                    f"Unassisted test   /   Start {q+1} of 144",
                                    "Learning is off. Each example is the first final detour solved by one side alone, when available.",
                                    PAIR)
                yield p, (3 if not i else 1)*cm.FPS
    yield pages[1], 12*cm.FPS


def render(out, practice, boost):
    d, live, frozen = pulse.collect(out, practice, boost=(boost, BOOST), arms=ARMS)
    lights = squares.lights(END, LIGHT_SEED)
    pages = overview(d), shared.chart(d, names=ARMS, order=ARMS)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    cm.chart(pages, out/"images/accuracy.png")
    shared.dashboard(out, d, live, frozen, lights, arms=ARMS, pair=PAIR, viewer=template())
    shared.video(out, sequence(d, live, frozen, lights, pages))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "practice", "boost"):
        parser.add_argument("--"+flag, type=Path, required=True)
    render(**vars(parser.parse_args()))
