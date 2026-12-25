"""Task 00445. Compare a constant teacher penalty with its click-dependent counterpart."""
import argparse
import json
from pathlib import Path

import numpy as np

from cursor_check import check_layouts, require, trials
import cursorblock_check as block
from cursorblock_scores import live
from cursorblock_world import TICKS
from cursorboost_scores import PRACTICE, checkpoint, matched
from cursormean_train import MEAN as PENALTY, TEACHERS
from cursorpractice_scores import responses
from cursorteach_eval import totals
from cursorteach_retention import overlap as retention
from cursorteach_scores import disagreement, drift, openings
from cursortrace_scores import compare, games
from cursortrace_stability import overlap
from folio_eval import archive
from ratecontrol_check import manifest, verified
import square_check

PRIOR = ("Control", "Slow", "Reward")
PAIRS = (("Reward", "Mean"), ("Mean", "Reward"), ("Mean", "Slow"), ("Mean", "Control"))
LATE = TICKS[-3:]


def constant_teacher(loss, penalty, errors, interval=10000):
    """Reduced counts refer to click discounts. Every update here uses the same penalty."""
    np.testing.assert_array_equal(penalty, np.full(len(errors), PENALTY, np.float32), strict=True)
    data = disagreement(loss, penalty, errors, interval)
    for row in [data["all"], *data["intervals"]]:
        row["reduced"] = 0
    exposure = dict(base=len(errors), reduced=0, triggers=0, renewals=0, following=0,
                    wrong_click=0, fraction=0., mean_penalty=PENALTY)
    return exposure, data


def recount(folder, initial):
    play = live(folder)
    play["responses"] = responses(folder, play)
    with np.load(folder/"stream.npz", allow_pickle=False) as data:
        require("rates" not in data and len(data["penalty"]) == play["all"]["moves"],
                "Unexpected schedule or incomplete teacher record")
        exposure, teacher = constant_teacher(data["teacher_loss"], data["penalty"], data["errors"])
    teacher["weights"] = drift(folder, "Mean", initial)
    return dict(live=play, teacher=teacher, exposure=exposure, scores={})


def check_average(exposure):
    n = exposure["base"] + exposure["reduced"]
    require(n == TICKS[-1] and exposure["mean_penalty"] == PENALTY and
            (exposure["base"] + .1*exposure["reduced"])/n == PENALTY,
            "Mismatch with the archived Reward schedule")


def read_teachers(out, teachers, files, arms, layouts):
    results = json.loads(verified(teachers, files, "teachers.json").read_text())
    new = json.loads((out/"teachers.json").read_text())
    require(set(results) == {"Slow", "Reward"} and set(new) == {"Mean"}, "Wrong teacher runs")
    results.update(new)
    late = {}
    for name, rows in results.items():
        flags = []
        require(set(rows) == set(map(str, LATE)), "Wrong teacher ages")
        for tick in LATE:
            def forecast(prefix):
                path = f"teachers/{name}/{prefix}{tick}.npz"
                return out/path if name == "Mean" else verified(teachers, files, path)

            with (np.load(forecast(""), allow_pickle=False) as empty,
                  np.load(forecast("block_"), allow_pickle=False) as blocked):
                for start, data in zip(layouts, (empty, blocked), strict=True):
                    np.testing.assert_array_equal(start, data["starts"], strict=True)
                require(totals(empty, blocked) == rows[str(tick)], "Teacher score mismatch")
                flags.append(blocked["hit"] > 0)
        arms[name]["readout"] = rows
        late[name+"Teacher"] = flags
    archive(out/"all_teachers.json", results, False)
    return late


def run(out, practice, teachers):
    files = manifest(teachers, TEACHERS)
    parent = manifest(practice, PRACTICE)
    prior = json.loads(verified(teachers, files, "summary.json").read_text())
    practice_data = json.loads(verified(practice, parent, "summary.json").read_text())
    require(prior["number"] == 429 and practice_data["number"] == 423, "Wrong source runs")
    reference = practice_data["arms"]["Explorer"]["scores"]
    initial = np.load(verified(practice, parent, "arms/Explorer/weights/0.npy"), allow_pickle=False)
    arms = {name: prior["arms"][name] for name in PRIOR}
    check_average(arms["Reward"]["exposure"])
    arms["Mean"] = recount(out/"arms/Mean", initial)
    folders = {name: (out if name == "Mean" else teachers)/"arms"/name for name in arms}
    starts, _ = trials()
    check_layouts(starts)
    fixtures = starts, square_check.render(), square_check.lights(), block.lights()
    changes = {f"{a}_vs_{b}": {} for a, b in PAIRS}
    navigation, choices = {}, {}
    detours = {name: [] for name in arms}
    late = {name: [] for name in arms}
    for tick in TICKS:
        t = str(tick)
        navigation[t], choices[t], wins = {}, {}, {}
        _, current, _ = checkpoint(folders["Mean"], tick, fixtures, practice, parent, reference[t])
        arms["Mean"]["scores"][t] = current
        for name, folder in folders.items():
            if name in PRIOR:
                for prefix in ("", "block_"):
                    verified(teachers, files, f"arms/{name}/forecasts/{prefix}{tick}.npz")
            row = arms[name]["scores"][t]
            checked = row.copy()
            wins[name], navigation[t][name] = games(folder, tick, checked)
            require(checked == row, "Changed direction or wrong-click totals")
            choices[t][name] = openings(folder, tick)
            detours[name].append(wins[name]["axial"])
            if tick in LATE:
                late[name].append(wins[name]["block"])
            print(name, tick, "empty", row["held"]["second"], "obstacles", row["block"]["hit"],
                  "detours", row["axial"]["hit"], "pairs", row["paired"]["three"], flush=True)
        if tick == 0:
            initial_wins = wins["Mean"]["block"]
            require(initial_wins.sum() == 46, "Unexpected original obstacle score")
            for item in wins.values():
                np.testing.assert_array_equal(item["block"], initial_wins, strict=True)
        for test, ref in PAIRS:
            changes[f"{test}_vs_{ref}"][t] = {
                k: matched(flags, wins[test][k]) for k, flags in wins[ref].items()}

    layouts = []
    for prefix in ("", "block_"):
        with np.load(folders["Mean"]/f"forecasts/{prefix}0.npz", allow_pickle=False) as data:
            layouts.append(data["starts"])
    late.update(read_teachers(out, teachers, files, arms, layouts))
    retained = {name: retention(initial_wins, np.stack(values)) for name, values in late.items()}
    stability = {name: overlap(np.stack(values)) for name, values in detours.items()}
    decisions = {f"{a}_vs_{b}": compare(arms, a, b) for a, b in PAIRS}
    archive(out/"retention.json", dict(ticks=list(LATE), arms=retained), False)
    archive(out/"stability.json", dict(ticks=list(TICKS), arms=stability), False)
    archive(out/"arrivals.json", navigation, False)
    archive(out/"openings.json", choices, False)
    archive(out/"summary.json", dict(number=430, arms=arms, matched=changes, decision=decisions), False)
    print("Verified", decisions, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "practice", "teachers"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
