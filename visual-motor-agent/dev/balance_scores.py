"""CPU scoring for tasks 00264–267, using the open letter and Discs readers.

Checkpoint rates use percentages, differences use percentage points. Training
times count ticks in the current run. For Long, first_below counts all A ticks
since the original fork, including the first 240k in the parent experiment.
"""
import argparse
import json
from pathlib import Path

from balance_train import schedule
import cross_scores as C
from folio_eval import archive
from recall_scores import pct
from trace_scores import reference


THIRD = ("Standard", "Reduced", "Dual")
GROUPS = (("Quarter",), THIRD, ("DualReplay",), ("Long", "LongSlow"))
SAVES = {arm: list(schedule(arm)[1]) for group in GROUPS for arm in group}


def study(out):
    found = {name for name in SAVES if (out/name).is_dir()}
    for group in GROUPS:
        if set(group) == found:
            return group
    raise ValueError(f"Expected one complete experiment, found {sorted(found)}")


def score_arm(folder, targets):
    name = folder.name
    tests = ["A", "D", "Discs"] if name in THIRD else ["A", "Discs"]
    info = json.loads((folder/"info.json").read_text())
    if info["arm"] != name or info["tests"] != tests:
        raise ValueError(f"Unexpected name or exams for {name}")
    times = info["saves"]
    if times != SAVES[name] or any(type(t) is not int for t in times):
        raise ValueError(f"Unexpected saves for {name}")

    results, letters, checkpoints = {}, {}, {}
    for key in tests:
        if key == "Discs":
            results[key] = C.motion(folder, times)
        else:
            results[key], letters[key] = C.letters(folder, key, times, targets[key])
    for t in times:
        scores = {k: C.percent(k, results[k][f"forecast_{t}"]) for k in tests}
        item = dict(pct=scores)
        if "D" in letters:
            item["pairs"] = C.paired(letters["A"][t], letters["D"][t],
                                     targets["A"][1]["correct"], targets["D"][1]["correct"])
        checkpoints[str(t)] = item
        print(name, t, scores, flush=True)
    row = dict(tests=tests, saves=times, results=results, checkpoints=checkpoints)
    archive(folder/"scores.json", row, False)
    return row


def rates(row, tick):
    return row["checkpoints"][str(tick)]["pct"]


def fork_scores(arms):
    scores = [rates(row, 0) for row in arms.values()]
    if any(x != scores[0] for x in scores[1:]):
        raise ValueError("Different scores at the shared fork")
    return scores[0]


def distances(folders):
    """Euclidean displacement of flattened predictor weights, excluding AdamW."""
    import numpy as np
    import torch

    def weights(folder, tick):
        w = torch.load(folder/f"{tick}.pt", map_location="cpu", weights_only=True)["weights"]
        if w.dtype != torch.float32 or w.ndim != 1 or not w.numel() or not torch.isfinite(w).all():
            raise ValueError(f"Invalid predictor in {folder} at {tick}")
        return w.numpy()

    start = weights(folders["Quarter"], 0)
    result = {}
    for key, folder in folders.items():
        if key != "Quarter" and not np.array_equal(weights(folder, 0), start):
            raise ValueError(f"{key} has different starting weights")
        end = weights(folder, 240000)
        if end.shape != start.shape:
            raise ValueError(f"{key} has a different predictor shape")
        delta = np.subtract(end, start, dtype=np.float64)
        result[key] = float(np.sqrt(np.square(delta).sum()))
    return result


def quarter(arms, distance):
    fork = fork_scores(arms)
    end = {k: rates(r, 240000) for k, r in arms.items()}
    trial = end["Quarter"]
    food = fork["Discs"] - trial["Discs"]
    a = end["G240"]["A"] - trial["A"]
    vs_live = {k: trial[k] - end["Live"][k] for k in ("A", "Discs")}
    return dict(fork=fork, endpoint=end, distance=distance, food_drop_pp=food, a_drop_pp=a,
                vs_live_pp=vs_live, protective=C.at_least(10, food) and C.at_least(5, a),
                competitive=C.at_least(min(vs_live.values()), -5))


def third(arms):
    fork = fork_scores(arms)
    first = {k: next((t for t in r["saves"] if C.at_least(pct(r, t, "D"), 70)), None)
             for k, r in arms.items()}
    standard = pct(arms["Standard"], 96000, "D")
    decisions = {}
    for name, row in arms.items():
        end = rates(row, 96000)
        pair = row["checkpoints"]["96000"]["pairs"]["disagree"]
        if not pair["total"]:
            raise ValueError("Joint test needs cells with different answers")
        joint = 100*pair["both"]/pair["total"]
        a = fork["A"] - end["A"]
        food = fork["Discs"] - end["Discs"]
        delay = None
        if first[name] is not None and first["Standard"] is not None:
            delay = first[name] - first["Standard"]
        passed = (C.at_least(end["D"], 70) and C.at_least(joint, 60)
                  and C.at_least(5, a) and C.at_least(10, food))
        decisions[name] = dict(first_70=first[name], initial_d_pct=fork["D"], final_d_pct=end["D"],
                               joint_pct=joint, a_drop_pp=a, food_drop_pp=food,
                               vs_standard_pp=end["D"]-standard, delay_ticks=delay, success=passed)
    return dict(arms=decisions)


def dual_replay(trial, replayed, live):
    arms = dict(DualReplay=trial, Replay=replayed)
    fork = fork_scores(dict(**arms, Live=live))
    worst = {k: min(pct(r, t, "Discs") for t in r["saves"][1:-1]) for k, r in arms.items()}
    minimum_a = {k: min(pct(r, t, "A") for t in r["saves"]) for k, r in arms.items()}
    before = {k: rates(r, 245000) for k, r in arms.items()}
    before["Live"] = rates(live, 240000)
    end = {k: rates(r, 246000) for k, r in arms.items()}
    gain = before["DualReplay"]["Discs"] - before["Live"]["Discs"]
    drop = before["Live"]["A"] - before["DualReplay"]["A"]
    protected = (C.at_least(worst["DualReplay"], fork["Discs"]-10)
                 and C.at_least(minimum_a["DualReplay"], fork["A"]-5))
    return dict(fork=fork, worst_food_pct=worst, minimum_a_pct=minimum_a, before_last=before,
                endpoint=end, vs_replay_pp=worst["DualReplay"]-worst["Replay"],
                food_gain_pp=gain, a_drop_pp=drop, protective=protected,
                added=C.at_least(gain, 5) and C.at_least(5, drop))


def long_gap(arms, main, consolidate, discs):
    """Read both sides of the continuation boundary once on a common time axis."""
    fork = rates(discs, 960000)
    floor = fork["Discs"] - 10
    previous = {"Long": (consolidate["Live"], 0), "LongSlow": (consolidate["Slow"], 0),
                "Main": (discs, 960000)}
    first, end = {}, {}
    for name, row in dict(**arms, Main=main).items():
        old, start = previous[name]
        if rates(old, start) != fork or rates(old, start+240000) != rates(row, 0):
            raise ValueError(f"Scores disagree across the {name} continuation")
        history = [(t-start, pct(old, t, "Discs")) for t in old["saves"] if start <= t < start+240000]
        history.extend((240000+t, pct(row, t, "Discs")) for t in row["saves"])
        first[name] = next((t for t, score in history if not C.at_least(score, floor)), None)
        end[name] = rates(row, 760000)

    def preserved(name):
        return (C.at_least(end[name]["Discs"], floor)
                and C.at_least(end[name]["A"], fork["A"]-5))

    gain = end["Long"]["Discs"] - end["Main"]["Discs"]
    drop = end["Main"]["A"] - end["Long"]["A"]
    return dict(fork=fork, endpoint=end, food_floor_pct=floor, first_below=first,
                food_gain_pp=gain, a_drop_pp=drop, preserved=preserved("Long"),
                slow_preserved=preserved("LongSlow"), improved=C.at_least(gain, 10) and C.at_least(5, drop))


def tables(out, spacing=None, replay=None, consolidate=None, absence=None, discs=None, arm=None):
    targets = C.targets()
    if arm is not None:
        if arm not in SAVES:
            raise ValueError(f"Unknown arm {arm}")
        return score_arm(out/arm, targets)
    arms = {name: score_arm(out/name, targets) for name in study(out)}
    if "Standard" in arms:
        decision = third(arms)
    else:
        prior = reference(consolidate, "consolidate")["arms"]
        if "Quarter" in arms:
            g240 = reference(spacing, "spacing")["arms"]["G240"]
            paths = dict(Quarter=out/"Quarter", Live=consolidate/"Live", G240=spacing/"G240")
            decision = quarter(dict(**arms, Live=prior["Live"], G240=g240), distances(paths))
        elif "DualReplay" in arms:
            old = reference(replay, "replay")["arms"]["Replay"]
            decision = dual_replay(arms["DualReplay"], old, prior["Live"])
        else:
            main = reference(absence, "absence")["arms"]["Main"]
            decision = long_gap(arms, main, prior, reference(discs, "discs")["Run"])
    report = dict(arms=arms, decision=decision)
    archive(out/"summary.json", report, False)
    print("Decision", decision, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--spacing", type=Path, help="vm-00244 results")
    parser.add_argument("--replay", type=Path, help="vm-00246 results")
    parser.add_argument("--consolidate", type=Path, help="vm-00247 results")
    parser.add_argument("--absence", type=Path, help="vm-00248 results")
    parser.add_argument("--discs", type=Path, help="vm-00241 results")
    parser.add_argument("--arm", choices=tuple(SAVES), help="Write one arm's scores without an aggregate decision")
    tables(**vars(parser.parse_args()))
