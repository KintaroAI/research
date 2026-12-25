"""Task 00445. Compare the timed and constant teacher penalties on identical open games."""
import argparse
import json
from pathlib import Path

import numpy as np

from command_media import page
import cursor_media as cm
from cursorblock_world import END, LIGHT_SEED
from cursormean_train import MEAN, TEACHERS
import cursorteach_media as teach
import cursortemp_media as shared
from priming_audit import require
from ratecontrol_check import manifest, verified
import square_world as squares

ARMS = ("Control", "Slow", "Reward", "Mean")
PAIR = ("Reward", "Mean")


def students(d):
    require(d["number"] == 430 and set(d["arms"]) == set(ARMS), "Unexpected comparison")
    arms = {name: d["arms"][name] for name in ARMS}
    for name in PAIR:
        require(arms[name]["exposure"]["mean_penalty"] == MEAN, "Different mean penalties")
    require(arms["Mean"]["exposure"]["reduced"] == 0, "Unexpected discount in Mean")
    return dict(number=430, arms=arms)


def collect(out, teachers):
    d = students(json.loads((out/"summary.json").read_text()))
    files = manifest(teachers, TEACHERS)

    def source(name, key):
        return out/key if name == "Mean" else verified(teachers, files, key)

    with np.load(source("Control", "arms/Control/forecasts/0.npz"), allow_pickle=False) as f:
        empty = f["starts"]
    readouts = {n: d["arms"][n]["readout"] for n in ARMS[1:]}
    return teach.collect_games(d, empty, readouts, source)


def template():
    """Adapt the teacher viewer while retaining the shared controls and test renderer."""
    s = teach.template().replace("VM 00429", "VM 00430")
    for old, new in (
            ("Teaching the cursor during play", "Timing the teacher penalty"),
            ("Can a teacher protect cursor control?", "Does the timing of a weaker penalty matter?"),
            ("Frozen keeps the original teacher. Slow and Reward move the teacher",
             "Slow, Reward and Mean move their teacher"),
            ("and the next three updates.</p>",
             "and the next three updates. Mean uses Reward’s average weight of 0.571546 on every update.</p>"),
            ("Shortcuts follow the right-hand model. With Reward selected on the right, jump to a renewal or the end of a discount.",
             "Shortcuts follow the right-hand model. Renewal and full penalty follow Reward on either side."),
            ("Every successful click starts a four-update window.",
             "Only Reward changes the weight. Its usual weight is 1, as in Slow. Mean always uses 0.571546. "
             "Each successful click by Reward starts a four-update window."),
            ("r.pulse?0.1:1", 'r.pulse?0.1:name==="Mean"?d.arms.Mean.exposure.mean_penalty:1'),
            ('const shortcuts=[', 'const reward=d.order.includes("Reward")&&live.Reward;\n const shortcuts=['),
            ('(r,i)=>i>0&&r.pulse===1&&rows[i-1].pulse&&rows[i-1].pulse<4',
             '(r,i)=>reward&&i>0&&reward[i].pulse===1&&reward[i-1].pulse&&reward[i-1].pulse<4'),
            ('(r,i)=>i>0&&!r.pulse&&rows[i-1].pulse',
             '(r,i)=>reward&&i>0&&!reward[i].pulse&&reward[i-1].pulse'),
            ('[["Control","Reward"],["Frozen","Slow"],["Slow","Reward"]]',
             '[["Reward","Mean"],["Slow","Mean"],["Control","Mean"]]'),
            ('Frozen:"Original teacher",Slow:"Moving teacher"',
             'Mean:"Moving teacher · Constant weight 0.571546",Slow:"Moving teacher · Constant weight 1"'),
            ('"Full weight"', '"Base updates"'),
            ('x.mean_penalty.toFixed(4)', 'x.mean_penalty.toFixed(6)'),
            ('compare("Control","Reward")', 'compare("Reward","Mean")')):
        require(s.count(old) == 1, "Missing teacher viewer element "+old)
        s = s.replace(old, new)
    return s


def overview(d):
    p = page(d, "Does the timing of a weaker penalty matter?", "One seed   /   Same starting weights")
    p.text(40, 141, "After each update a moving teacher closes 0.01% of the weight gap to its student.", 19, cm.NOTE)
    labels = ("No teacher. The student learns from the executed command and the actual board.",
              "Moving teacher with a constant disagreement weight of 1.",
              "Weight 1 falls to 0.1 on each successful click and the next three updates.",
              "Constant weight 0.571546, the average used by Reward during its 100,000 decisions.")
    n = d["arms"]["Reward"]["exposure"]["reduced"]
    caption = f"Reward discounted {n:,} updates. Equal average weights can still give different penalties as the forecasts change."
    return teach.overview_rows(p, d, labels, caption)


def examples(frozen):
    """Show the first detour won only by each of the two schedules, when available."""
    trials = [frozen[name][END]["block"][72:216] for name in ARMS]
    chosen = set()
    for i, games in enumerate(zip(*trials, strict=True)):
        reward, mean = (bool(g["h"][0]) for g in games[-2:])
        if reward != mean and reward not in chosen:
            chosen.add(reward)
            winner = "Reward" if reward else "Mean"
            yield "block", i, games, f"First forced detour that {winner} solved and {'Mean' if reward else 'Reward'} missed."
    if not chosen:
        yield "block", 0, tuple(t[0] for t in trials), "Reward and Mean agree on all 144 detour outcomes."
    empty = [frozen[name][END]["empty"][:180] for name in ARMS]
    for i, games in enumerate(zip(*empty, strict=True)):
        if len({bool(g["h"][1]) for g in games}) > 1:
            yield "empty", i, games, "First empty layout where the four students differ in success."
            return
    yield "empty", 0, tuple(t[0] for t in empty), "All students agree on all 180 empty game outcomes."


def sequence(d, live, frozen, lights, pages):
    yield pages[0], 15*cm.FPS
    for lo, hi, focus in teach.windows(live, other="Mean"):
        print("Live decisions", lo+1, "through", hi, "highlight", focus+1, flush=True)
        for i in range(lo, hi):
            yield teach.live_page(d, live, lights, i), (3 if i in (lo, focus) else 2)*cm.FPS
    for kind, start, games, note in examples(frozen):
        last = max(len(g["a"]) for g in games)
        print(kind, start+1, [g["a"] for g in games], flush=True)
        for t in range(last+1):
            p = teach.test_page(d, games, kind, start, t, note=note)
            yield p, (3 if t in (0, last) else 1)*cm.FPS
    yield pages[1], 13*cm.FPS


def render(out, teachers):
    d, live, frozen = collect(out, teachers)
    lights = squares.lights(END, LIGHT_SEED)
    pages = overview(d), shared.chart(d, names=ARMS, order=ARMS)
    (out/"images").mkdir(exist_ok=True)
    (out/"videos").mkdir(exist_ok=True)
    cm.chart(pages, out/"images/accuracy.png")
    shared.dashboard(out, d, live, frozen, lights, arms=ARMS, pair=PAIR, viewer=template())
    shared.video(out, sequence(d, live, frozen, lights, pages))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "teachers"):
        parser.add_argument("--"+flag, type=Path, required=True)
    render(**vars(parser.parse_args()))
