"""Task 00443. Compare reduced post-click learning with Constant and Boost."""
import argparse
import json
from pathlib import Path

import numpy as np

from cursor_check import array, check_layouts, require, trials
import cursorblock_check as block
from cursorblock_scores import live
from cursorblock_world import TICKS
from cursorboost_scores import PRACTICE, checkpoint, exposure, matched
from cursorpractice_scores import responses
from cursortrace_scores import BOOST, compare, games
from cursortrace_stability import overlap
from folio_eval import archive
from movecheck import SOURCE
from ratecontrol_check import manifest, verified
import square_check

CONTROLS = ("Constant", "Boost")


def reduced(hit, wrong, rates):
    """Take the union of four-step windows. A renewal is also a new trigger."""
    n = len(hit)
    array(hit, (n,), bool, "success")
    array(wrong, (n,), bool, "wrong click")
    require(n and not (hit & wrong).any(), "Inconsistent clicks")
    following = np.zeros(n, bool)
    for lag in (1, 2, 3):
        following[lag:] |= hit[:-lag]
    changed = hit | following
    expected = np.where(changed, 1.5e-6, 3.e-6).astype(np.float32)
    np.testing.assert_array_equal(rates, expected, strict=True)
    count = int(changed.sum())
    return dict(base=n-count, dipped=count, triggers=int(hit.sum()),
                renewals=int((hit & following).sum()), following=int((~hit & following).sum()),
                wrong_click=int((wrong & changed).sum()), fraction=count/n,
                mean_rate=((n-count)*3.e-6 + count*1.5e-6)/n)


def recount(folder, name):
    play = live(folder)
    play["responses"] = responses(folder, play)
    with np.load(folder/"stream.npz", allow_pickle=False) as stream:
        c, g, _ = stream["before"].T
        click = stream["actions"] == b"C"
        hits, wrong = click & (c == g), click & (c != g)
        require(("rates" in stream) == (name != "Constant"), "Unexpected rate history")
        if name == "Dip":
            window = reduced(hits, wrong, stream["rates"])
        else:
            window = exposure(hits, wrong, stream["rates"] if name == "Boost" else None)
    require(hits.sum() == play["all"]["hits"] and wrong.sum() == play["all"]["wrong_click"],
            "Different click counts")
    return dict(live=play, exposure=window, scores={})


def run(out, parent, practice, boost):
    manifest(parent, SOURCE)
    files = manifest(practice, PRACTICE)
    sources = {"Constant": (practice, files), "Boost": (boost, manifest(boost, BOOST))}
    info = json.loads(verified(practice, files, "practice/info.json").read_text())
    old = json.loads(verified(*sources["Boost"], "summary.json").read_text())
    require(info["parent"] == SOURCE and info["number"] == 423 and old["number"] == 424,
            "Wrong source runs")
    folders = {name: root/"arms/Explorer" for name, root in
               (("Constant", practice), ("Boost", boost), ("Dip", out))}
    arms = {}
    for name, folder in folders.items():
        if name in sources:
            verified(*sources[name], "arms/Explorer/stream.npz")
        row = arms[name] = recount(folder, name)
        if name in sources:
            row["scores"] = old["arms"][name]["scores"]
            require(row == old["arms"][name], f"Changed control counts for {name}")
        print(name, row["exposure"], flush=True)

    starts, _ = trials()
    check_layouts(starts)
    fixtures = starts, square_check.render(), square_check.lights(), block.lights()
    differences = {f"Dip_vs_{name}": {} for name in CONTROLS}
    navigation = {}
    detours = {name: [] for name in arms}
    for tick in TICKS:
        t = str(tick)
        control = arms["Constant"]["scores"][t]
        ref, current, paired = checkpoint(folders["Dip"], tick, fixtures, practice, files, control)
        require(ref == control, "Different archived practice scores")
        arms["Dip"]["scores"][t] = current
        wins, navigation[t] = {}, {}
        for name, folder in folders.items():
            row = arms[name]["scores"][t]
            source, hashes = sources.get(name, (folder, None))
            wins[name], navigation[t][name] = games(source, tick, row, hashes)
            detours[name].append(wins[name]["axial"])
            print(name, t, "empty pairs", row["held"]["second"], "block hits", row["block"]["hit"],
                  "three-turn pairs", row["paired"]["three"], "detours", row["axial"]["hit"], flush=True)
        for name in CONTROLS:
            differences[f"Dip_vs_{name}"][t] = {
                k: matched(flags, wins["Dip"][k]) for k, flags in wins[name].items()}
        require(differences["Dip_vs_Constant"][t] == paired, "Inconsistent paired counts")
    decisions = {f"Dip_vs_{name}": compare(arms, "Dip", name) for name in CONTROLS}
    result = dict(number=428, arms=arms, matched=differences, decision=decisions)
    stability = {name: overlap(np.stack(values)) for name, values in detours.items()}
    archive(out/"stability.json", dict(ticks=list(TICKS), arms=stability), False)
    archive(out/"arrivals.json", navigation, False)
    archive(out/"summary.json", result, False)
    print("Verified", decisions, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "practice", "boost"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
