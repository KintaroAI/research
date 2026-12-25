"""Task 00444. Recount actual outcomes, teacher disagreement and matched frozen games."""
import argparse
import json
from pathlib import Path

import numpy as np

from cursor_check import array, check_layouts, require, trials
import cursorblock_check as block
from cursorblock_scores import live
from cursorblock_world import TICKS
from cursorboost_scores import PRACTICE, checkpoint, matched
from cursordip_openings import counts
from cursorpractice_scores import responses
from cursortrace_scores import compare, games
from cursortrace_stability import overlap
from folio_eval import archive
from movecheck import SOURCE
from ratecontrol_check import manifest, verified
import square_check

CONTROLS = ("Constant", "Control")  # Archived Explorer, then the matched training card.
STUDENTS = ("Frozen", "Slow", "Reward")
LEARNERS = ("Control", *STUDENTS)
PAIRS = tuple((name, ref) for ref in CONTROLS for name in STUDENTS) + (
    ("Control", "Constant"), ("Slow", "Frozen"), ("Reward", "Slow"))


def exposure(name, hit, wrong, penalty):
    """Reconstruct the union of the four-decision windows from successful clicks."""
    n = len(hit)
    array(hit, (n,), bool, "success")
    array(wrong, (n,), bool, "wrong click")
    require(n and not (hit & wrong).any(), "Inconsistent click events")
    require(name in (*CONTROLS, *STUDENTS) and (penalty is None) == (name in CONTROLS),
            "Missing or unexpected teacher")
    trigger = hit if name == "Reward" else np.zeros(n, bool)
    active = np.convolve(trigger, np.ones(4, np.int32))[:n]
    reduced = active > 0
    if penalty is not None:
        expected = np.where(reduced, .1, 1.).astype(np.float32)
        np.testing.assert_array_equal(penalty, expected, strict=True)
    count = int(reduced.sum())
    return dict(base=n-count, reduced=count, triggers=int(trigger.sum()),
                following=int((reduced & ~hit).sum()), renewals=int((hit & (active > 1)).sum()),
                wrong_click=int((reduced & wrong).sum()), fraction=count/n,
                mean_penalty=None if penalty is None else ((n-count)+.1*count)/n)


def disagreement(loss, penalty, errors, interval=10000):
    """Compare predictions on this student's own trajectory, before the current update."""
    n = len(penalty)
    array(loss, (n, 2), np.float32, "teacher errors")
    array(penalty, (n,), np.float32, "penalty weights")
    array(errors, (n, 3), np.float32, "student errors")
    require(n > 0 and interval > 0 and n % interval == 0, "Incomplete teacher interval")
    for x in (loss, penalty, errors):
        require(np.isfinite(x).all() and (x >= 0.).all(), "Invalid prediction errors or weights")
    require((loss[:, 1] <= 1.).all(), "Teacher pixel error out of range")
    both = loss.astype(np.float64).sum(axis=1)
    observed = errors[:, :2].astype(np.float64).sum(axis=1)

    def row(start, end):
        span = slice(start, end)
        latent, pixel = loss[span].mean(axis=0, dtype=np.float64)
        return dict(start=start+1, end=end, latent=float(latent), pixel=float(pixel),
                    disagreement=float(both[span].mean()),
                    weighted=float((penalty[span]*both[span]).mean()),
                    observed=float(observed[span].mean()),
                    reduced=int((penalty[span] < 1.).sum()))

    return dict(all=row(0, n), intervals=[row(t-interval, t) for t in range(interval, n+1, interval)])


def distances(initial, student, teacher):
    """Relative Euclidean distance, normalized by the initial predictor's norm."""
    require(initial.ndim == 1, "Expected flat weights")
    for x in (initial, student, teacher):
        array(x, initial.shape, np.float32, "predictor")
        require(np.isfinite(x).all(), "Nonfinite weights")
    start, current, reference = (v.astype(np.float64) for v in (initial, student, teacher))
    norm = np.linalg.norm(start)
    require(norm > 0., "Zero initial predictor")
    return dict(student=float(np.linalg.norm(current-start)/norm),
                teacher=float(np.linalg.norm(reference-start)/norm),
                gap=float(np.linalg.norm(current-reference)/norm))


def drift(folder, name, initial):
    result = {}
    for t in TICKS:
        student = np.load(folder/f"weights/{t}.npy", allow_pickle=False)
        teacher = np.load(folder/f"teacher/{t}.npy", allow_pickle=False)
        if t == 0:
            np.testing.assert_array_equal(student, initial, strict=True)
        if t == 0 or name == "Frozen":
            np.testing.assert_array_equal(teacher, initial, strict=True)
        result[str(t)] = distances(initial, student, teacher)
    return result


def recount(folder, name, initial):
    play = live(folder)
    play["responses"] = responses(folder, play)
    row = dict(live=play, scores={})
    with np.load(folder/"stream.npz", allow_pickle=False) as stream:
        c, g, _ = stream["before"].T
        click = stream["actions"] == b"C"
        hit, wrong = click & (c == g), click & (c != g)
        n = len(click)
        require(int(hit.sum()) == play["all"]["hits"] and int(wrong.sum()) == play["all"]["wrong_click"],
                "Different live click counts")
        require(("teacher_loss" in stream) == ("penalty" in stream) and "rates" not in stream,
                "Unexpected training fields")
        penalty = stream["penalty"] if "penalty" in stream else None
        row["exposure"] = exposure(name, hit, wrong, penalty)
        if name in STUDENTS:
            array(penalty, (n,), np.float32, "penalty")
            row["teacher"] = disagreement(stream["teacher_loss"], penalty, stream["errors"])
            row["teacher"]["weights"] = drift(folder, name, initial)
    return row


def openings(folder, tick):
    result = {}
    for key, prefix, n in (("empty", "", 180), ("obstacles", "block_", 360)):
        with np.load(folder/f"forecasts/{prefix}{tick}.npz", allow_pickle=False) as f:
            item = counts(f["starts"][:n], f["actions"][:n])
        require(item["total"] == n == sum(item["openings"].values()), "Incomplete opening commands")
        result[key] = item
    require(result["empty"]["target_left"] == result["empty"]["target_right"] == 75,
            "Unbalanced empty games")
    return result


def run(out, parent, practice):
    manifest(parent, SOURCE)
    files = manifest(practice, PRACTICE)
    info = json.loads(verified(practice, files, "practice/info.json").read_text())
    old = json.loads(verified(practice, files, "summary.json").read_text())
    require(info["parent"] == SOURCE and info["number"] == old["number"] == 423, "Wrong practice")
    control = old["arms"]["Explorer"]
    verified(practice, files, "arms/Explorer/stream.npz")
    initial = np.load(verified(practice, files, "arms/Explorer/weights/0.npy"), allow_pickle=False)
    folders = {"Constant": practice/"arms/Explorer", **{n: out/"arms"/n for n in LEARNERS}}
    np.testing.assert_array_equal(np.load(folders["Control"]/"weights/0.npy", allow_pickle=False),
                                  initial, strict=True)
    arms = {}
    for name, folder in folders.items():
        row = arms[name] = recount(folder, name, initial)
        print(name, row["exposure"], row.get("teacher", {}).get("all"), flush=True)
    require(arms["Constant"]["live"] == control["live"], "Changed archived live scores")
    starts, _ = trials()
    check_layouts(starts)
    fixtures = starts, square_check.render(), square_check.lights(), block.lights()
    changes = {f"{a}_vs_{b}": {} for a, b in PAIRS}
    navigation, choices = {}, {}
    detours = {name: [] for name in arms}
    for tick in TICKS:
        t = str(tick)
        navigation[t], choices[t], wins, paired = {}, {}, {}, {}
        # The archived Explorer predates the direction and wrong-click counts.
        # checkpoint() adds those fields from the pinned layouts and actions.
        for name in LEARNERS:
            ref, current, paired[name] = checkpoint(folders[name], tick, fixtures, practice, files,
                                                    control["scores"][t])
            require(arms["Constant"]["scores"].setdefault(t, ref) == ref, "Changed reference scores")
            arms[name]["scores"][t] = current
        for name, folder in folders.items():
            row = arms[name]["scores"][t]
            source, hashes = (practice, files) if name == "Constant" else (folder, None)
            wins[name], navigation[t][name] = games(source, tick, row, hashes)
            detours[name].append(wins[name]["axial"])
            choices[t][name] = openings(folder, tick)
            print(name, t, "empty pairs", row["held"]["second"], "block hits", row["block"]["hit"],
                  "three-turn pairs", row["paired"]["three"], "detours", row["axial"]["hit"], flush=True)
        for test, ref in PAIRS:
            changes[f"{test}_vs_{ref}"][t] = {
                k: matched(flags, wins[test][k]) for k, flags in wins[ref].items()}
            if ref == "Constant":
                require(changes[f"{test}_vs_{ref}"][t] == paired[test], "Inconsistent matched games")
    decisions = {f"{a}_vs_{b}": compare(arms, a, b) for a, b in PAIRS}
    stability = {name: overlap(np.stack(values)) for name, values in detours.items()}
    archive(out/"stability.json", dict(ticks=list(TICKS), arms=stability), False)
    archive(out/"arrivals.json", navigation, False)
    archive(out/"openings.json", choices, False)
    archive(out/"summary.json", dict(number=429, arms=arms, matched=changes, decision=decisions), False)
    print("Verified", decisions, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent", "practice"):
        parser.add_argument("--"+flag, type=Path, required=True)
    run(**vars(parser.parse_args()))
