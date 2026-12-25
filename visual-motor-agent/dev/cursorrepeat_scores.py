"""Task 00442. Compare sampling after a repeated board with Trace and Adaptive."""
import argparse
import json
from pathlib import Path

import numpy as np

from cursor_check import check_layouts, require, trials
import cursorblock_check as block
from cursorblock_scores import events
from cursorblock_world import TICKS
from cursorboost_scores import PRACTICE, checkpoint, matched
from cursortemp_credit import attribution
from cursortemp_scores import TRACE, recount
from cursortrace_scores import compare, games
from cursortrace_stability import overlap
from folio_eval import archive
from movecheck import SOURCE
from ratecontrol_check import manifest, verified
import square_check

TEMP_RUN = "d3212df40b4ef48d859b98cc55c2085ce15880558ec575afde924fdb0bf3f825"
CONTROLS = ("Trace", "Adaptive")


def context(data, starts):
    """Count visits from scratch within each attempt, including unchanged boards."""
    seen = set()
    repeat = np.empty(len(starts), bool)
    for i, (start, before, after) in enumerate(zip(starts, data["before"], data["after"], strict=True)):
        if start:
            seen.clear()
        seen.add(tuple(before))
        repeat[i] = tuple(after) in seen
    np.testing.assert_array_equal(repeat, data["repeated"], strict=True)
    previous = np.r_[False, repeat[:-1]] & ~starts
    changed = data["actions"] != data.get("greedy", data["actions"])
    return dict(after_repeat=int(previous.sum()), changed_after_repeat=int((changed & previous).sum()),
                changed_other=int((changed & ~previous).sum()),
                changed_to_new=int((changed & previous & ~repeat).sum()))


def details(folder, name, row):
    keys = ("before", "after", "actions", "proposed", "reset", "familiarity", "repeated")
    if name != "Trace":
        keys += ("greedy",)
    with np.load(folder/"stream.npz", allow_pickle=False) as f:
        data = {k: f[k] for k in keys}
    flags = events(data)
    counts = context(data, flags["starts"])
    sampling = row["sampling"]
    require(counts["changed_after_repeat"] + counts["changed_other"] == sampling["sampled"],
            "Inconsistent changes by board history")
    if name == "Repeat":
        require(counts["after_repeat"] == sampling["temperature_counts"]["0.05"] and
                counts["changed_other"] == 0, "Unexpected sampling outside a repetition")
    if name == "Trace":
        return counts, None
    c, g, _ = data["before"].T
    credit = attribution(flags, c == g, data["greedy"], data["actions"])
    require(credit["sampled"] == sampling["sampled"] and
            credit["credited"] == row["eligibility"]["credited_movements"],
            "Different totals for sampled actions or credited movements")
    return counts, credit


def run(out, parent, practice, trace, temp_run):
    manifest(parent, SOURCE)
    files = manifest(practice, PRACTICE)
    info = json.loads(verified(practice, files, "practice/info.json").read_text())
    sources = {"Trace": (trace, manifest(trace, TRACE)), "Adaptive": (temp_run, manifest(temp_run, TEMP_RUN))}
    old = json.loads(verified(*sources["Trace"], "summary.json").read_text())
    prior = json.loads(verified(*sources["Adaptive"], "summary.json").read_text())
    require(info["parent"] == SOURCE and info["number"] == 423 and
            old["number"] == 425 and prior["number"] == 426, "Wrong source runs")
    require(old["arms"]["Trace"]["scores"] == prior["arms"]["Trace"]["scores"],
            "Trace scores differ across archives")

    folders = {"Trace": trace/"arms/Trace", "Adaptive": temp_run/"arms/Adaptive", "Repeat": out/"arms/Repeat"}
    arms, contexts, credits = {}, {}, {}
    for name, folder in folders.items():
        if name in sources:
            verified(*sources[name], f"arms/{name}/stream.npz")
        row = arms[name] = recount(folder, name)
        if name in sources:
            row["scores"] = prior["arms"][name]["scores"]
            require(row == prior["arms"][name], f"Changed {name} counts")
        contexts[name], credit = details(folder, name, row)
        if credit is not None:
            credits[name] = credit
        print(name, row["sampling"], contexts[name], credit, flush=True)
    previous = json.loads(verified(*sources["Adaptive"], "sampled_credit.json").read_text())
    require(credits["Adaptive"] == previous["Adaptive"], "Changed Adaptive credit")

    starts, _ = trials()
    check_layouts(starts)
    fixtures = starts, square_check.render(), square_check.lights(), block.lights()
    differences = {f"Repeat_vs_{name}": {} for name in CONTROLS}
    navigation = {}
    detours = {name: [] for name in arms}
    for tick in TICKS:
        t = str(tick)
        control = old["arms"]["Constant"]["scores"][t]
        ref, current, _ = checkpoint(folders["Repeat"], tick, fixtures, practice, files, control)
        require(ref == control, "Different archived practice scores")
        arms["Repeat"]["scores"][t] = current
        wins, navigation[t] = {}, {}
        for name, folder in folders.items():
            if name in sources:
                for prefix in ("", "block_"):
                    verified(*sources[name], f"arms/{name}/forecasts/{prefix}{t}.npz")
            row = arms[name]["scores"][t]
            wins[name], navigation[t][name] = games(folder, tick, row)
            detours[name].append(wins[name]["axial"])
            print(name, t, "empty pairs", row["held"]["second"], "block hits", row["block"]["hit"],
                  "three-turn pairs", row["paired"]["three"], "detours", row["axial"]["hit"], flush=True)
        for name in CONTROLS:
            differences[f"Repeat_vs_{name}"][t] = {
                k: matched(flags, wins["Repeat"][k]) for k, flags in wins[name].items()}

    decisions = {f"Repeat_vs_{name}": compare(arms, "Repeat", name) for name in CONTROLS}
    result = dict(number=427, arms=arms, matched=differences, decision=decisions, repeat_context=contexts)
    stability = {name: overlap(np.stack(values)) for name, values in detours.items()}
    archive(out/"stability.json", dict(ticks=list(TICKS), arms=stability), False)
    archive(out/"arrivals.json", navigation, False)
    archive(out/"sampled_credit.json", credits, False)
    archive(out/"summary.json", result, False)
    print("Verified", decisions, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "practice", "trace", "temp-run"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
