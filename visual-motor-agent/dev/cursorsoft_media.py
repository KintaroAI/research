"""Task 00449. Replay sampling during the frozen pilot and learning, then remove it at test."""
import argparse
import json
from pathlib import Path

import numpy as np

from command_media import page
from cursor_media import BLUE, FPS, INK, MINT, NOTE, PALE, PEACH, PINE, RUST, chart
import cursorblock_media as block
import cursorblock_world as world
from cursorfade_media import CODES, verify_commands
from cursorfork import ARMS as STUDENTS, LIMIT, REPS
from cursorfork_media import AXES, WORD, replay
from cursorsoft import AGE, ARMS, END, PARENT, SEED, TAPES, TEMP, TICKS, reference
from cursorstretch_media import compressed
from cursortemp_media import probabilities, video
from priming_audit import require
from ratecontrol_check import manifest, verified


MODES = ("carry_off", "carry_on")
COLORS = ("#624494", RUST, BLUE, PINE)
LABELS = ("Ramp · greedy", "Ramp · sampled", "Greedy · +100k", "Mild · +100k")
N = 480*REPS


def policy(raw, greedy, picked, scores, visits, draws):
    """Check both stages of selection. Sampled actions can undo a visit override."""
    verify_commands(scores, visits, greedy, raw, .18)
    if draws is None:
        np.testing.assert_array_equal(picked, greedy, strict=True)
        return
    p = probabilities(scores-.18*visits, TEMP)
    ix = (p.cumsum(1)[:, :-1] <= draws[:, None]).sum(1)
    np.testing.assert_array_equal(picked, CODES[ix], strict=True)
    return p[np.arange(len(ix)), ix]


def grid_games(path, starts, visits, sampled):
    """Store proposed, visit-adjusted and played commands on each trajectory."""
    with np.load(path, allow_pickle=False) as f:
        a, p, b, h = (f[k] for k in ("actions", "proposed", "boards", "hit"))
        raw, levels = f["brightness"], f["familiarity"]
        greedy = f["greedy"] if sampled else a
        u = f["uniform"] if sampled else None
    require(len(a) == len(starts)*(TAPES if sampled else 1), "Missing paired trials")
    active = a != b""
    if sampled:
        np.testing.assert_array_equal(u, np.random.default_rng(SEED).random(a.shape), strict=True)
    if not visits:
        levels.fill(0)
    prob = policy(p[active], greedy[active], a[active], raw[active], levels[active], u[active] if sampled else None)
    if sampled:
        chances = np.zeros(a.shape, np.float64)
        chances[active] = prob
    games = []
    for i in range(len(a)):
        r = replay(dict(start=starts[i % len(starts)]), a[i], p[i], b[i], h[i], visits or sampled)
        r["g"] = greedy[i].tobytes().rstrip(b"\0").decode("ascii")
        if sampled:
            r["chance"] = chances[i, :len(r["a"])].tolist()
        games.append(r)
    return games


def check_grid(rows, earlier, info, scores):
    """Match each sampled game to its baseline, even when total wins are unchanged."""
    masks = []
    for axis in AXES:
        for group in ("all", "eligible", "reserved", "adjacent", "far"):
            ids = [i for i, x in enumerate(info) if x["axis"] == axis and
                   (group in ("all", x["group"]) or group == "eligible" and x["group"] != "reserved")]
            masks.append((scores[axis][group], np.array(ids, int)))
    for mode in MODES:
        base = np.array([r["h"] > 0 for r in earlier[mode]], bool)
        hits = np.array([r["h"] > 0 for r in rows[mode]], bool)
        changes = np.array([sum(a != g for a, g in zip(r["a"], r["g"], strict=True)) for r in rows[mode]])
        require(len(base) == len(info) and len(hits) in (len(base), TAPES*len(base)), "Invalid comparison")
        for totals, i in masks:
            idx = np.concatenate([i+t*len(base) for t in range(len(hits)//len(base))])
            pre = base[idx % len(base)]
            post = hits[idx]
            values = dict(n=len(idx), hit=int(post.sum()), before=int(pre.sum()),
                          gained=int((~pre & post).sum()), lost=int((pre & ~post).sum()),
                          sampled=int(changes[idx].sum()))
            require(all(totals[mode][k] == v for k, v in values.items()), "Grid comparison differs")


def grids(out, fork, d):
    with np.load(reference(fork, "Ramp/grid/inputs.npz"), allow_pickle=False) as f:
        starts, reps = f["starts"].tolist(), f["rep"]
    require(len(starts) == N, "Wrong grid length")
    info = []
    for (c, g, b), rep in zip(starts, reps, strict=True):
        group = "reserved" if b in world.reserved(g) else "adjacent" if world.base.distance(g, b) == 1 else "far"
        info.append(dict(axis="vertical" if c % 6 == g % 6 else "horizontal", group=group,
                         start=[c, g, b], rep=int(rep)+1))
    baseline, pilot, final = {}, {}, {}
    for name in STUDENTS:
        baseline[name] = {m: grid_games(reference(fork, f"{name}/grid/{m}.npz"), starts, m == "carry_on", False)
                          for m in MODES}
        pilot[name] = {m: grid_games(out/"pilot"/name/f"{m}.npz", starts, m == "carry_on", True) for m in MODES}
        check_grid(pilot[name], baseline[name], info, d["pilot"][name])
    for name in ARMS:
        final[name] = {m: grid_games(out/"arms"/name/"grid"/f"{m}.npz", starts, m == "carry_on", False)
                       for m in MODES}
        check_grid(final[name], baseline["Ramp"], info, d["arms"][name]["grid"])
    check_grid(final["Mild"], final["Greedy"], info, d["grid_comparison"])
    return dict(info=info, baseline=baseline, pilot=pilot, final=final)


def check_live(live):
    segments = live["intervals"]
    require(len(segments) == 10 and all(r["start"] == 10000*i+1 and r["end"] == 10000*(i+1)
                                        and r["hits"]+r["timeouts"] == r["goals"] > 0
                                        for i, r in enumerate(segments)), "Bad interval")
    for k in ("hits", "goals", "timeouts", "sampled", "adjusted", "moves"):
        require(sum(row[k] for row in segments) == live["all"][k], "Inconsistent live total")


def collect(out, parent, fork):
    d = json.loads((out/"summary.json").read_text())
    require(d["number"] == 434 and set(d["arms"]) == set(ARMS), "Wrong study")
    files = manifest(parent, PARENT)
    with np.load(verified(parent, files, f"arms/Ramp/forecasts/{AGE}.npz"), allow_pickle=False) as f:
        empty = f["starts"]
    games = grids(out, fork, d)
    tests = {}
    for name in ARMS:
        folder = out/"arms"/name
        arm = d["arms"][name]
        check_live(arm["live"])
        tests[name] = {}
        for tick in TICKS:
            loc = folder/"forecasts"
            pair = dict(block=block.games(loc/f"block_{tick}.npz", world.trials(), True),
                        empty=block.games(loc/f"{tick}.npz", empty, False))
            block.check_scores(pair, arm["scores"][str(tick)])
            tests[name][tick] = pair
        require(tests[name][0] == tests["Greedy"][0], "Different initial tests")
    games["tests"] = tests
    return d, games


def dashboard(out, d, games):
    source = json.dumps(games, separators=(",", ":"), allow_nan=False).encode()
    data = dict(archive=compressed(source), arms=d["arms"], pilot=d["pilot"], comparison=d["grid_comparison"],
                divergence=d["divergence"], decision=d["decision"], labels=LABELS, colors=COLORS,
                ticks=TICKS, tapes=TAPES, order=ARMS)
    text = Path(__file__).with_suffix(".html").read_text()
    # Use the same native 64 by 64 board and cursor renderer as the original matched test.
    prior = Path(__file__).with_name("cursorfork_media.html").read_text()
    start = prior.index("function draw(")
    draw = prior[start:prior.index("function event(", start)]
    require(text.count("__PAYLOAD__") == text.count("__DRAW__") == 1, "Missing viewer data")
    value = json.dumps(data, separators=(",", ":"), allow_nan=False)
    (out/"comparison.html").write_text(text.replace("__DRAW__", draw).replace("__PAYLOAD__", value))


def cell(p, x, y, width, value, n):
    rate = value/n
    p.box(x, y-11, width, 22, PALE, 4)
    if value:
        p.box(x, y-11, width*rate, 22, "#badfd5", 4)
    p.text(x+width/2, y, f"{rate:.1%}", 17, INK, True, "mm")


def tested(d):
    p = page(d, "Does the skill survive without sampling?", "Frozen students    /    No visit rule")
    p.text(40, 133, "Both branches continued Ramp for 100k decisions. Counts compare Greedy and Mild on the same original tests.", 19, NOTE)
    p.text(40, 183, "Added play", 17, NOTE, True)
    for i, (label, n) in enumerate(zip(("Vertical", "Horizontal", "Two targets", "Obstacles", "Pairs"),
                                       (72, 72, 180, 360, 36), strict=True)):
        x = 253+214*i
        p.text(x, 174, f"{label} / {n}", 17, INK, True, "mm")
        for j, arm in enumerate(ARMS):
            p.text(x-47+94*j, 205, arm, 16, COLORS[j+2], True, "mm")
    for i, t in enumerate(TICKS):
        y = 239+31*i
        if i % 2 == 0:
            p.box(40, y-15, 1200, 30, "white", 3)
        p.text(48, y, f"{t:,}", 17, INK, t in TICKS[-2:])
        for j, name in enumerate(ARMS):
            stats = d["arms"][name]["scores"][str(t)]
            values = (stats["directions"]["vertical"], stats["directions"]["horizontal"],
                      stats["held"]["second"], stats["block"]["hit"], stats["paired"]["three"])
            for k, v in enumerate(values):
                p.text(206+214*k+94*j, y, str(v), 17, COLORS[j+2], t in TICKS[-2:], "mm")
    p.text(40, 529, "Pairs count two opposite layouts solved in three turns each. Two-target games require both clicks.", 18, NOTE)
    p.text(40, 570, "Goal at 75k and 100k    /    Mild adds ≥12 vertical wins and loses ≤6 horizontal and ≤9 two-target wins.", 18, INK, True)
    for i, t in enumerate(TICKS[-2:]):
        row = d["decision"]["late"][str(t)]
        x = 40+605*i
        p.box(x, 603, 590, 82, MINT if row["passes"] else PEACH, 10)
        p.text(x+19, 626, f'{t//1000}k    /    Goal {"met" if row["passes"] else "missed"}', 19, INK, True)
        p.text(x+19, 660, f'Vertical {row["vertical"]:+}     Horizontal {row["horizontal"]:+}     Two targets {row["empty"]:+}', 18, INK)
    return p


def frozen(d, pilot):
    title = "Does mild sampling help immediately?" if pilot else "After training, both students choose greedily"
    p = page(d, title, "Post-click history    /    Frozen students")
    p.text(40, 134, ("Four sampled games per input. Both students use temperature 0.01. The greedy result repeats for each game."
                      if pilot else "Four histories per layout. Compare both final students with the same starting Ramp student."), 18, NOTE)
    headers = (("Student", "Target", "Block", "Visits", "Trials", "Greedy", "Sampled", "Gained", "Lost") if pilot else
               ("Target", "Block", "Visits", "Trials", "Ramp", "Greedy", "Mild", "Gained", "Lost"))
    xs = ((89, 216, 353, 480, 590, 742, 932, 1098, 1204) if pilot else
          (105, 235, 357, 465, 603, 787, 971, 1113, 1204))
    for x, label in zip(xs, headers, strict=True):
        p.text(x, 178, label, 17, NOTE, True, "mm")
    for j, name in enumerate(STUDENTS if pilot else ["Ramp"]):
        for k, axis in enumerate(AXES):
            for l, group in enumerate(("reserved", "eligible")):
                for m, mode in enumerate(MODES):
                    y = 213+j*215+k*108+l*52+m*25 if pilot else 224+k*180+l*85+m*38
                    if pilot:
                        row = d["pilot"][name][axis][group][mode]
                        rates = (row["before"], row["hit"])
                    else:
                        row = d["grid_comparison"][axis][group][mode]
                        base = d["arms"]["Greedy"]["grid"][axis][group][mode]["before"]
                        rates = (base, row["before"], row["hit"])
                    labels = (axis.title() if not l+m else "", ("Reserved" if not l else "Familiar") if not m else "",
                              "On" if m else "Off", f'{row["n"]:,}')
                    if pilot:
                        labels = (name if not k+l+m else "", *labels)
                    size = 17 if pilot else 18
                    for i, label in enumerate(labels):
                        p.text(xs[i], y, label, size, PINE if i == 0 else INK, i == 0, "mm")
                    for x, count in zip(xs[len(labels):-2], rates, strict=True):
                        cell(p, x-83, y, 166, count, row["n"])
                    p.text(xs[-2], y, f'{row["gained"]:,}', size, INK, True, "mm")
                    p.text(xs[-1], y, f'{row["lost"]:,}', size, INK, True, "mm")
    p.text(40, 647 if pilot else 595,
           ("Gains and losses count pairs where sampling changes success. Trials on the same board are related."
            if pilot else "Gains and losses compare Mild with Greedy at 100k. Both students have sampling off, including Mild."), 18, NOTE)
    p.text(40, 684 if pilot else 645,
           "Reserved target–block pairs were excluded from play. All familiar layouts occurred in the original recording.", 18, NOTE)
    return p


def learning(d):
    p = page(d, "What happened during play?", "100k decisions    /    Learning on")
    p.text(40, 134, "Both branches resumed the same game. Mild sampled after the visit penalty at temperature 0.01.", 19, NOTE)
    entries = [d["arms"][name]["live"] for name in ARMS]
    pivot = d["divergence"]["actions"]
    detail = f"The first different move came on decision {pivot:,}." if pivot else "The two action streams matched."
    p.text(40, 176, detail+" Later boards can differ between branches.", 19, INK)
    for x, label in zip((48, 314, 515, 716, 922, 1124),
                        ("Decisions", "Greedy", "Mild", "Difference", "Sampled moves", "Draw differed")):
        p.text(x, 222, label, 17, NOTE, True, "lm" if x == 48 else "mm")
    for i in range(11):
        y = 260+31*i
        rows = [arm["intervals"][i] if i < 10 else arm["all"] for arm in entries]
        if i % 2 == 0:
            p.box(40, y-15, 1200, 30, "white", 4)
        p.text(48, y, f'{rows[0]["start"]:,} – {rows[0]["end"]:,}' if i < 10 else "All decisions", 17, INK, i >= 9)
        for j, row in enumerate(rows):
            cell(p, 224+j*201, y, 180, row["hits"], row["goals"])
        rates = [r["hits"]/r["goals"] for r in rows]
        p.text(716, y, f'{100*(rates[1]-rates[0]):+.2f} pp', 17, INK, True, "mm")
        p.text(922, y, f'{rows[1]["moves"]:,}', 17, NOTE, False, "mm")
        p.text(1124, y, f'{rows[1]["sampled"]:,}', 17, RUST, True, "mm")
    p.text(40, 625, "Success counts attempts ending with a click. The difference shows Mild minus Greedy in percentage points.", 18, NOTE)
    p.text(40, 667, "Draw differed counts moves where Mild sampled a command other than its own highest scoring choice.", 18, NOTE)
    return p


def sample(games, mode, index):
    """Two views of the starting student plus a single greedy test of each continuation."""
    i = index % len(games["info"])
    return [games["baseline"]["Ramp"][mode][i], games["pilot"]["Ramp"][mode][index],
            *(games["final"][arm][mode][i] for arm in ARMS)]


def examples(games):
    """Show both outcomes of a sampling change, then seek a retained change on the same grid."""
    n = len(games["info"])
    reserved = [i for i, x in enumerate(games["info"]) if x["group"] == "reserved" and x["axis"] == "vertical"]
    for mode, subject, preferred in (("carry_on", "Sampling", 1), ("carry_on", "Sampling", -1),
                                     ("carry_off", "Training", None)):
        ids = [i+n*t for t in range(TAPES if preferred else 1) for i in reserved]
        for index in ids:
            games4 = sample(games, mode, index)
            a, b = games4[:2] if preferred else games4[2:]
            sign = int(bool(b["h"]))-int(bool(a["h"]))
            if sign == preferred or preferred is None and sign:
                reason = f'{subject}    /    First {"gain" if sign > 0 else "loss"}' if preferred else "Training    /    First different result"
                break
        else:
            if preferred:
                continue
            index = ids[0]
            reason = "Training    /    No change in wins, first layout"
        yield mode, index, reason


def step_text(g, t):
    if not t:
        return "Starting board", "", NOTE
    a, p, greedy = (g[k][t-1] for k in ("a", "p", "g"))
    if a != greedy:
        prob = g["chance"][t-1]
        value = "<0.1%" if 0 < prob < .0005 else f"{prob:.1%}"
        return f"{WORD[greedy]} → {WORD[a]}", f"Draw chose {WORD[a]} at {value}", RUST
    if p != greedy:
        return f"{WORD[p]} → {WORD[a]}", "Visit rule", BLUE
    return WORD[a], "Top score", INK


def scene(info, games, mode, index, reason, turn):
    name = "on" if mode == "carry_on" else "off"
    caption = f"Visits {name}    /    Grid {index % N+1}    /    Draw {index//N+1}    /    Turn {turn}"
    p = page(dict(number=434), "Reserved vertical detour", caption)
    p.text(40, 137, reason, 20, INK, True)
    p.text(1240, 137, "Same board, post-click history and lighting", 18, NOTE, False, "rm")
    for x, label in ((38, "Initial check    /    Same Ramp student"), (646, "After 100k    /    Both tested greedily")):
        p.box(x, 172, 596, 37, MINT, 8)
        p.text(x+298, 190, label, 19, PINE, True, "mm")
    _, target, obstacle = info["start"]
    for j, g in enumerate(games):
        x = 38+304*j
        t = min(turn, len(g["a"]))
        done = t == len(g["a"])
        status = f'Solved on {t}' if done and g["h"] else "Timed out" if done else "In play" if t else "Ready"
        p.box(x, 221, 292, 409, "white", 12)
        p.text(x+146, 251, LABELS[j], 19, COLORS[j], True, "mm")
        p.tile(x+34, 276, 224, world.draw(g["c"][t], target, obstacle))
        command, detail, color = step_text(g, t)
        p.text(x+146, 526, command, 19, color, True, "mm")
        p.text(x+146, 555, detail, 17, NOTE, False, "mm")
        p.box(x+18, 580, 256, 35, (MINT if g["h"] else PEACH) if done else PALE, 6)
        p.text(x+146, 597, status, 17, INK, True, "mm")
    p.text(40, 660, "Each board follows the executed move. An arrow shows a change from the top choice at the indicated stage.", 18, NOTE)
    p.text(40, 691, "Watch for a click on the ring. The students have 12 turns. Finished games hold the last board.", 18, NOTE)
    return p


def intro():
    p = page(dict(number=434), "Does a sampled move become a learned skill?", "One pair of continuations")
    p.text(40, 140, "Each student predicts five command squares. A move can take the highest score or sample from those scores.", 19, NOTE)
    for j, label in enumerate(("1    /    Immediate effect", "2    /    Learned effect")):
        x = 40+j*608
        p.box(x, 195, 590, 332, "white", 14)
        p.text(x+25, 237, label, 24, PINE, True)
        lines = (("Freeze Ramp and Mean.", "Try the same boards with and without sampling.",
                  "Temperature is 0.01 for sampled commands.", "No training uses these pilot games."),
                 ("Continue Ramp in two branches for 100k moves.", "Greedy takes the top command. Mild samples.",
                  "Both students learn from their own moves.", "Then turn sampling off and test both students."))[j]
        for k, line in enumerate(lines):
            p.text(x+25, 298+k*57, line, 19, INK, k == 3)
    p.text(40, 587, "In each detour, guide the cross around a gray block and click the ring within 12 decisions.", 21, INK, True)
    p.text(40, 644, "The visit rule lowers the scores of moves that led to familiar destinations. We test with it on and off.", 19, NOTE)
    return p


def sequence(pages, games):
    yield intro(), 12*FPS
    yield pages[1], 15*FPS
    for mode, index, reason in examples(games):
        four = sample(games, mode, index)
        info = games["info"][index % N]
        print(mode, index+1, reason, [g["a"] for g in four], flush=True)
        end = max(len(g["a"]) for g in four)
        for t in range(end+1):
            yield scene(info, four, mode, index, reason, t), (4 if t == 0 or t == end else 1)*FPS
    yield pages[2], 14*FPS
    yield pages[3], 14*FPS
    yield pages[0], 18*FPS


def render(out, parent, fork):
    d, games = collect(out, parent, fork)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    pages = [tested(d), frozen(d, True), learning(d), frozen(d, False)]
    chart(pages, out/"images/accuracy.png")
    dashboard(out, d, games)
    video(out, sequence(pages, games))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "parent", "fork"):
        parser.add_argument("--"+arg, type=Path, required=True)
    render(**vars(parser.parse_args()))
