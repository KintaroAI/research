"""Tasks 00255–256. Score the single-world control and the alternating predictor.

Character counts follow shift_scores. "opposite" denotes the other character rule's
one-step answer, even where it coincides with the correct answer. The joint criteria
use only cells where the two answers differ. Discs held/lost rates are fractions
averaged over recordings. Checkpoint and retention percentages use a 0–100 scale.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import cross_data as data
import shift_scores as S
from switch_scores import acquired

CHECKS = (959500, 960000)
AWAY = (48000, 240000)
BACK = (2000, 6000)


def targets():
    """Match final grids, then verify the three measured views under each rule."""
    exams = {test: data.exam(test) for test in ("A", "D")}
    for sample in exams.values():
        for key, length in (("history", 24), ("future", 8)):
            x = sample[key]
            if x.shape != (7, S.STARTS, length, 16) or x.dtype != np.uint8:
                raise ValueError(f"Invalid glyph {key}")
    last = exams["A"]["history"][:, :, -1]
    if not (np.sort(last, axis=-1) == np.arange(16)).all() or not (last == last[:1]).all():
        raise ValueError("Expected matching permutations across ages")
    next_page = {"A": np.roll(last, 1, axis=-1), "D": data.substitute(last, 1)}
    result = {}
    for test, other in (("A", "D"), ("D", "A")):
        history = exams[test]["history"]
        if not np.array_equal(history[:, :, -1], last):
            raise ValueError("The two histories end on different grids")
        answer = next_page[test]
        if np.any(np.all(history == answer[:, :, None], axis=-1)):
            raise ValueError("A target page occurs in the observed history")
        truth = S.views(exams[test]["future"])
        if not (np.all(truth[:, :, :2] == answer[:, :, None])
                and np.array_equal(truth[:-1, :, 2], last[:-1])
                and np.array_equal(truth[-1, :, 2], answer[-1])):
            raise ValueError(f"Incorrect {test} rule or clock")
        controls = dict(copy=S.GLYPHS[last], correct=S.GLYPHS[answer],
                        opposite=S.GLYPHS[next_page[other]])
        result[test] = S.GLYPHS[truth], controls
    return result


def letters(folder, test, saves, target):
    """Read each archive once. Only the +7 glyphs and clear flags are needed for pairing."""
    truth, controls = target
    results, predictions = {}, {}
    for key, page in controls.items():
        ids = np.broadcast_to(page[:, :, None], truth.shape)
        results[key] = S.summarize(truth, controls, dict(external=(ids, np.ones_like(ids, bool))))
    optical = S.predictions(folder/f"{test}_optical.npz", "Pixels")
    results["optical"] = S.summarize(truth, controls, optical)
    for tick in saves:
        key = f"forecast_{tick}"
        answers = S.predictions(folder/f"{test}_{key}.npz", "Pixels")
        if tick == 0:
            initial = answers
        results[key] = S.summarize(truth, controls, answers, initial)
        predictions[tick] = tuple(x[:, :, 0] for x in answers["external"])
    return results, predictions


def motion(folder, saves):
    import cross_discs

    history, future = cross_discs.cases()
    for x, length in ((history, 24), (future, 8)):
        if x.shape != (cross_discs.ROWS, length, 64, 64) or x.dtype != np.uint8:
            raise ValueError("Invalid Discs exam")
    copy = np.broadcast_to(history[:, -1:], future.shape)
    results = dict(copy=cross_discs.score(copy), correct=cross_discs.score(future))
    for key in ["optical", *(f"forecast_{tick}" for tick in saves)]:
        path = folder/f"Discs_{key}.npz"
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != {"pixels"}:
                raise ValueError(f"Unexpected archive fields in {path}")
            pixels = archive["pixels"]
        if pixels.shape != future.shape or pixels.dtype != np.uint8:
            raise ValueError(f"Invalid pixels in {path}")
        results[key] = cross_discs.score(pixels)
    return results


def paired(a, d, target_a, target_d):
    """Count all cells and the cells that require different answers, by age too."""
    hit_a, hit_d = a[0] == target_a, d[0] == target_d
    both = hit_a & hit_d
    clear = both & a[1] & d[1]
    different = target_a != target_d

    def group(index):
        def counts(mask):
            a, d, joint, readable = (x[index][mask] for x in (hit_a, hit_d, both, clear))
            return dict(total=a.size, A=int(a.sum()), D=int(d.sum()), both=int(joint.sum()),
                        both_clear=int(readable.sum()))

        pages = both[index].all(-1)
        full = dict(**counts(slice(None)), frame_total=pages.size, both_frames=int(pages.sum()))
        return dict(all=full, disagree=counts(different[index]))

    return dict(**group(slice(None)), ages={str(i): group(i) for i in S.AGES})


def percent(test, row):
    if test == "Discs":
        return 100*float(row["food"]["held"])
    glyph = row["plus7"]["external"]
    return 100*glyph["correct"]/glyph["total"]


def floor(test, readings):
    baselines = [percent(test, readings[key]) for key in ("copy", "forecast_0")]
    if test != "Discs":
        baselines.append(6.25)
    return max(baselines)+10


def at_least(x, boundary):
    # Allow only floating-point roundoff for the recording-averaged motion rates.
    return x >= boundary-1.e-12


def checkpoint(results, tick, pairs=None):
    key = f"forecast_{tick}"
    scores, passed = {}, {}
    for test, readings in results.items():
        scores[test] = percent(test, readings[key])
        if test == "Discs":
            passed[test] = at_least(scores[test], floor(test, readings))
        else:
            passed[test] = acquired(*(readings[name]["plus7"]["external"]
                                      for name in (key, "forecast_0", "copy")))
    record = dict(pct=scores, acquired=passed)
    if pairs is not None:
        diff = pairs["disagree"]
        hits, n = diff["both"], diff["total"]
        record.update(pairs=pairs,
                      reliable=n > 0 and all(passed.values()) and 4*hits >= n,
                      strong=n > 0 and min(scores.values()) >= 70 and 5*hits >= 3*n)
    return record


def decision(run):
    """Establish acquisition at both checks before interpreting loss or return."""
    other = run["tests"][1]
    rows = run["checkpoints"]
    pre = [rows[str(t)] for t in CHECKS]
    passed = {test: all(row["acquired"][test] for row in pre) for test in run["tests"]}
    eligible = passed[other]
    start = pre[-1]["pct"][other]
    threshold = floor(other, run["results"][other])
    away, back = {}, {}
    for offset in AWAY:
        score = rows[str(CHECKS[-1]+offset)]["pct"][other]
        drop = start-score
        away[str(offset)] = dict(pct=score, drop_pp=drop, substantial=eligible and at_least(drop, 10),
                                 lost=eligible and not at_least(score, threshold))
    for offset in BACK:
        score = rows[str(CHECKS[-1]+AWAY[-1]+offset)]["pct"][other]
        back[str(offset)] = dict(pct=score, recovered=eligible and at_least(score, start-2))
    result = dict(test=other, checks=list(CHECKS), acquired=passed, joint_acquired=all(passed.values()),
                  floor_pct=threshold, pre_pct=start, away=away, back=back)
    if other == "D":
        result.update(reliable=all(row["reliable"] for row in pre), strong=all(row["strong"] for row in pre))
    return result


def arm(folder, tests, saves, targets_by_test):
    results, predictions, rows = {}, {}, {}
    for test in tests:
        if test == "Discs":
            results[test] = motion(folder, saves)
        else:
            results[test], predictions[test] = letters(folder, test, saves, targets_by_test[test])
    for tick in saves:
        joint = None
        if tests == ["A", "D"]:
            joint = paired(predictions["A"][tick], predictions["D"][tick],
                           targets_by_test["A"][1]["correct"], targets_by_test["D"][1]["correct"])
        row = checkpoint(results, tick, joint)
        rows[str(tick)] = row
        extra = ("disagreements", joint["disagree"]) if joint else ()
        print(folder.name, tick, row["pct"], "acquired", row["acquired"], *extra, flush=True)
    return dict(tests=tests, saves=list(saves), results=results, checkpoints=rows)


def tables(out):
    meta = {name: json.loads((out/name/"info.json").read_text()) for name in ("Solo", "Run")}
    tests = meta["Run"]["tests"]
    if tests not in (["A", "D"], ["A", "Discs"]) or meta["Solo"]["tests"] != tests[1:]:
        raise ValueError("Mismatched tests for Solo and Run")
    for name, saves in (("Solo", data.SOLO), ("Run", data.MIXED)):
        ticks = meta[name]["saves"]
        if ticks != list(saves) or any(type(t) is not int for t in ticks):
            raise ValueError(f"Unexpected {name} checkpoints")
    targets_by_test = targets()
    solo = arm(out/"Solo", tests[1:], data.SOLO, targets_by_test)
    run = arm(out/"Run", tests, data.MIXED, targets_by_test)
    report = dict(Solo=solo, Run=run, decision=decision(run))
    S.F.archive(out/"summary.json", report, False)
    print("Pre-gap acquisition and retention", report["decision"], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    tables(**vars(parser.parse_args()))
