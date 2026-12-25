"""Task 00447. How much survives a half-million decisions of autonomous play?"""
import argparse
from fractions import Fraction
import json
from pathlib import Path

import numpy as np

from cursor_check import array, check_layouts, require, trials
import cursorblock_check as block
from cursorblock_scores import events
from cursorboost_scores import matched
from cursorcold_scores import PAIRS, checkpoint, openings, schedule, tests
from cursorstretch import ARMS, DEMOS, END, LATE, PARENT, PLAY, PRACTICE, READOUT, START
from cursorteach_eval import totals
from cursorteach_scores import distances
from cursortrace_stability import overlap
from deepgrowth_scores import identical
from folio_eval import archive
from ratecontrol_check import manifest, verified
from selfplay_scores import COMMANDS
import square_check


def demo_hits(out, practice):
    files = manifest(practice, PRACTICE)
    with (np.load(out/"demos.npz", allow_pickle=False) as data,
          np.load(verified(practice, files, "practice/demos.npz"), allow_pickle=False) as old):
        teach = array(data["teach"], (END, 4), np.uint8, "demonstrations")
        blocks = array(data["blocks"], (END, 2), np.uint8, "obstacles")
        identical(dict(old), dict(teach=teach[:START], blocks=blocks[:START]))
    cursor, goal, after, _ = teach.T
    hits = cursor == goal
    require(np.array_equal(hits, goal != after) and np.array_equal(hits, blocks[:, 0] != blocks[:, 1])
            and not hits[START-3:START].any() and not hits[-3:].any(),
            "Unexpected demonstration clicks or unfinished discount at a boundary")
    return hits


def live(data):
    """Form events once over the whole life. A resolved attempt belongs to its last decision."""
    require(len(data["actions"]) == END, "Incomplete autonomous play")
    flags = events(data)

    def row(lo, hi):
        span = slice(lo, hi)

        def counts(k):
            return {cmd: int((data[k][span] == cmd.encode()).sum()) for cmd in COMMANDS}

        return dict(start=lo+1, end=hi, moves=hi-lo,
                    board_mse=float(data["errors"][span, 2].mean(dtype=np.float64)),
                    commands=counts("actions"), proposals=counts("proposed"),
                    **{name: int(values[span].sum()) for name, values in flags.items()})

    def intervals(length):
        return [row(t-length, t) for t in range(length, END+1, length)]

    changed = np.flatnonzero(flags["overrides"])
    following = np.flatnonzero(flags["after_collision"])
    last = data["actions"][following-1]
    repeats = data["proposed"][following] == last
    responses = dict(repeated_proposal=int(repeats.sum()),
                     overrides=int(flags["overrides"][following].sum()),
                     redirected=int((repeats & (data["actions"][following] != last)).sum()))
    return dict(all=row(0, END), intervals=intervals(10000), blocks=intervals(100000),
                first_override=int(changed[0])+1 if len(changed) else None, responses=responses)


def drift(folder, ticks, initial, source):
    """Check each arm against its own parent on resumption and at the switch."""
    result = {}
    for tick in ticks:
        vectors = []
        for kind in ("weights",) if folder.name == "Control" else ("weights", "teacher"):
            current = np.load(folder/kind/f"{tick}.npy", allow_pickle=False)
            if tick == ticks[0]:
                np.testing.assert_array_equal(current, np.load(source(kind), allow_pickle=False), strict=True)
            vectors.append(current)
        if len(vectors) == 2:
            result[str(tick)] = distances(initial, *vectors)
    return result


def recount(out, parent, files, name, initial, demo=None):
    demos = demo is not None
    folder = out/("demos" if demos else "arms")/name
    result = {}
    with np.load(folder/"stream.npz", allow_pickle=False) as stream:
        # The separate verification step audits all 500k raw square forecasts.
        data = {k: stream[k] for k in stream.files if k != "squares"}
    if demos:
        path = verified(parent, files, f"demos/{name}/stream.npz")
        with np.load(path, allow_pickle=False) as old:
            identical(dict(old), {k: v[:START] for k, v in data.items()})
        hits, wrong = demo, np.zeros_like(demo)
    else:
        play = result["live"] = live(data)
        c, g, _ = data["before"].T
        click = data["actions"] == b"C"
        hits, wrong = click & (c == g), click & (c != g)
        require(hits.sum() == play["all"]["hits"] and wrong.sum() == play["all"]["wrong_click"],
                "Different click counts")

    def source(kind):
        if demos:
            return verified(parent, files, f"demos/{name}/{kind}/{START}.npy")
        return out/"demos"/name/kind/f"{END}.npy"

    prefix = "demo_" if demos else ""
    result[prefix+"exposure"], teacher = schedule(name, demos, data, hits, wrong)
    weights = drift(folder, DEMOS if demos else PLAY, initial, source)
    if teacher is not None:
        teacher["weights"] = weights
        result[prefix+"teacher"] = teacher
    return result


def trend(checks):
    """First sampled maximum. Losses from it are descriptive, not a fixed reference test."""
    ticks = sorted(map(int, checks))
    scores = {t: int(checks[str(t)].sum()) for t in ticks}
    peak = max(scores, key=scores.get)
    end = scores[ticks[-1]]
    return dict(peak_tick=peak, peak=scores[peak], end=end, change=end-scores[ticks[0]],
                drop_from_peak=scores[peak]-end)


def acquisition(scores):
    def crossing(key):
        return next((t for t in DEMOS if scores[str(t)]["held"][key] >= 144), None)
    return dict(first_144=crossing("second"), first_144_single=crossing("hit"))


def phase(out, arms, fixtures, parent, files, previous, demos):
    sub, key, ticks = ("demos", "practice", DEMOS) if demos else ("arms", "scores", PLAY)
    wins, navigation, choices = {}, {}, {}
    changes = {f"{a}_vs_{b}": {} for a, b in PAIRS}
    for name in arms:
        arms[name][key] = {}
    for tick in ticks:
        t = str(tick)
        wins[t], navigation[t], choices[t] = {}, {}, {}
        for name in arms:
            folder = out/sub/name
            reference = None
            if demos and tick == START:
                for prefix in ("", "block_"):
                    verified(parent, files, f"demos/{name}/forecasts/{prefix}{t}.npz")
                reference = parent/"demos"/name/"forecasts", START
            elif not demos and not tick:
                reference = out/"demos"/name/"forecasts", END
            row, wins[t][name], navigation[t][name] = checkpoint(folder, tick, fixtures, reference)
            if reference is not None:
                prior = previous[name] if demos else arms[name]
                require(row == prior["practice"][str(reference[1])], "Boundary scores differ")
            arms[name][key][t] = row
            choices[t][name] = openings(folder, tick)
            print(key, name, t, "first", row["held"]["hit"], "both", row["held"]["second"],
                  "obstacles", row["block"]["hit"], "detours", row["axial"]["hit"],
                  "pairs", row["paired"]["three"], flush=True)
        for a, b in PAIRS:
            changes[f"{a}_vs_{b}"][t] = {
                k: matched(flags, wins[t][a][k]) for k, flags in wins[t][b].items()}
    return wins, changes, navigation, choices


def retention(checks):
    """Distinguish original wins kept at every check from those lost and won back."""
    initial = checks["0"]

    def counts(current):
        item = matched(initial, current)
        return dict(retained=item["both"], acquired=item["gained"], lost=item["lost"],
                    acquired_ids=item["gained_ids"], lost_ids=item["lost_ids"])

    rows = {}
    kept = initial.copy()
    for tick in PLAY:
        t = str(tick)
        kept &= checks[t]
        row = rows[t] = counts(checks[t])
        row["always"] = int(kept.sum())
        row["regained"] = row["retained"]-row["always"]
    late = np.stack([checks[str(t)] for t in PLAY[-3:]])
    return dict(initial=int(initial.sum()), initial_ids=(np.flatnonzero(initial)+1).tolist(),
                checks=rows, all_three=counts(late.all(axis=0)), any_check=counts(late.any(axis=0)),
                first_to_end=matched(checks[str(START)], checks[str(END)]), trend=trend(checks))


def shared(wins, a, b, key):
    """Restrict each pairwise comparison to layouts both solved at the switch."""
    common = wins["0"][a][key] & wins["0"][b][key]
    rows = {}
    for t, step in wins.items():
        x, y = step[a][key][common], step[b][key][common]
        rows[t] = dict(a=int(x.sum()), b=int(y.sum()), both=int((x & y).sum()),
                       neither=int((~x & ~y).sum()))
    return dict(initial=int(common.sum()), checks=rows)


def retained(out, wins):
    keys = wins["0"]["Control"]
    rows, stability = {}, {}
    for name in ARMS:
        rows[name] = {k: retention({t: step[name][k] for t, step in wins.items()}) for k in keys}
        stability[name] = overlap(np.stack([wins[str(t)][name]["axial"] for t in PLAY]))
    common = {f"{a}_vs_{b}": {k: shared(wins, a, b, k) for k in keys} for a, b in PAIRS}
    archive(out/"retention.json", dict(ticks=list(PLAY), late=list(PLAY[-3:]), arms=rows,
                                       shared=common), False)
    archive(out/"stability.json", dict(ticks=list(PLAY), arms=stability), False)


def read_teachers(out, arms, fixtures):
    results = json.loads((out/"teachers.json").read_text())
    require(set(results) == set(ARMS[1:]), "Unexpected teacher arms")
    for name, scores in results.items():
        require(set(scores) == set(map(str, READOUT)), "Unexpected teacher ages")
        for tick in READOUT:
            _, empty, blocked = tests(out/"teachers"/name, tick, fixtures)
            require(totals(empty, blocked) == scores[str(tick)], "Teacher score mismatch")
        arms[name]["readout"] = scores


def rate(row):
    return Fraction(row["hits"], row["goals"])


def comparison(arm, prior):
    """Separate the later switch at equal play age from further time in this play run."""
    def row(score, real):
        return dict(empty=score["held"]["second"], first=score["held"]["hit"],
                    block=score["block"]["hit"], axial=score["axial"]["hit"],
                    pairs=score["paired"]["three"], hits=real["hits"], goals=real["goals"])

    live_scores = arm["live"]
    first, last = live_scores["blocks"][0], live_scores["blocks"][-1]
    prior_live = prior["live"]["all"]
    return dict(prior=row(prior["scores"][str(START)], prior_live),
                first_block=row(arm["scores"][str(START)], first),
                last_block=row(arm["scores"][str(END)], last),
                whole=row(arm["scores"][str(END)], live_scores["all"]),
                first_vs_prior_pp=float(100*(rate(first)-rate(prior_live))),
                last_vs_first_pp=float(100*(rate(last)-rate(first))))


def decisions(arms):
    """Keep vm-00431's criteria. Both final tests must pass independently."""
    def compare(a, b):
        gain = rate(arms[a]["live"]["all"])-rate(arms[b]["live"]["all"])
        late = {}
        for t in LATE:
            x, y = arms[a]["scores"][t], arms[b]["scores"][t]
            late[t] = dict(block=x["block"]["hit"]-y["block"]["hit"],
                           detours=x["axial"]["hit"]-y["axial"]["hit"],
                           empty=x["held"]["second"]-y["held"]["second"])
        inference = all(x["block"] >= 18 for x in late.values())
        guards = all(x["detours"] >= 0 and x["empty"] >= -9 for x in late.values())
        floors = {}
        for name in (a, b):
            scores = arms[name]["scores"]
            floors[name] = dict(retained=all(scores[t]["held"]["second"] >= 144 for t in LATE),
                                anticipates=all(scores[t]["paired"]["three"] >= 18 for t in LATE))
        return dict(live_gain_pp=float(100*gain), live=gain >= Fraction(1, 20), late=late,
                    inference=inference, guards=guards, guarded_inference=inference and guards, floors=floors)
    return {f"{a}_vs_{b}": compare(a, b) for a, b in PAIRS}


def run(out, parent, practice, demos_only=False):
    files = manifest(parent, PARENT)
    old = json.loads(verified(parent, files, "summary.json").read_text())
    require(old["number"] == 431 and set(old["arms"]) == set(ARMS), "Unexpected parent")
    previous = old["arms"]
    hits = demo_hits(out, practice)
    initial = np.load(verified(parent, files, "demos/Control/weights/0.npy"), allow_pickle=False)
    starts, _ = trials()
    check_layouts(starts)
    fixtures = starts, square_check.render(), square_check.lights(), block.lights()
    arms = {name: recount(out, parent, files, name, initial, hits) for name in ARMS}
    wins, changes, nav, choices = phase(out, arms, fixtures, parent, files, previous, True)
    for name, arm in arms.items():
        arm["acquisition"] = acquisition(arm["practice"])
        arm["demo_trend"] = {k: trend({t: step[name][k] for t, step in wins.items()})
                             for k in wins[str(START)][name]}
    archive(out/"demos.json", dict(number=432, arms=arms, matched=changes,
                                   arrivals=nav, openings=choices), False)
    if demos_only:
        return

    for name in ARMS:
        arms[name].update(recount(out, parent, files, name, initial))
    wins, changes, nav, choices = phase(out, arms, fixtures, parent, files, previous, False)
    read_teachers(out, arms, fixtures)
    retained(out, wins)
    archive(out/"arrivals.json", nav, False)
    archive(out/"openings.json", choices, False)
    comparisons = {k: comparison(arm, previous[k]) for k, arm in arms.items()}
    archive(out/"summary.json", dict(number=432, arms=arms, matched=changes, decision=decisions(arms),
                                     comparison=comparisons), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "practice"):
        parser.add_argument("--"+flag, type=Path, required=True)
    parser.add_argument("--demos-only", action="store_true")
    run(**vars(parser.parse_args()))
