"""Task 00244. Pair right and left forecasts on the same board, cell and display age.

summary.json retains the separate readings produced by shift_scores. The new
pairs.json counts joint outcomes at +7. All rates in the decision are percentages.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import shift_scores as S


TESTS = ("right", "left")


def counts(right, left, truth_r, truth_l):
    """Common right/left require both forecasts to give the same directional answer."""
    r, clear_r = right
    l, clear_l = left
    hit_r, hit_l = r == truth_r, l == truth_l
    both = hit_r & hit_l
    clear = both & clear_r & clear_l
    return dict(total=both.size, right=int(hit_r.sum()), left=int(hit_l.sum()),
                both=int(both.sum()), both_clear=int(clear.sum()),
                right_only=int((hit_r & ~hit_l).sum()), left_only=int((hit_l & ~hit_r).sum()),
                neither=int((~hit_r & ~hit_l).sum()),
                common_right=int((hit_r & (l == truth_r)).sum()),
                common_left=int((hit_l & (r == truth_l)).sum()),
                frame_total=both.size//16, both_frames=int(both.all(-1).sum()),
                both_clear_frames=int(clear.all(-1).sum()))


def acquired(current, initial, copy):
    """Ten points above all three exact baselines and two above initial clear hits."""
    n = current["total"]
    if n != initial["total"] or n != copy["total"] or n % 16:
        raise ValueError("Inconsistent cell counts")
    baseline = max(initial["correct"], copy["correct"], n//16)
    return (100*(current["correct"]-baseline) >= 10*n
            and 100*(current["clear_correct"]-initial["clear_correct"]) >= 2*n)


def criteria(row, acquisition):
    n = row["total"]
    reliable = all(acquisition.values()) and 100*row["both"] >= 25*n
    strong = 100*min(row["right"], row["left"]) >= 70*n and 100*row["both"] >= 60*n
    return dict(acquired=acquisition, reliable=reliable, strong=strong)


def decision(saves, rows):
    """Both checks must pass independently at the last two saves."""
    last = saves[-2:]
    scores = [(100*rows[str(t)][test]/rows[str(t)]["total"], t, test)
              for t in last for test in TESTS]
    # Retain the earlier checkpoint then the rightward test when tied.
    worst, tick, test = min(scores, key=lambda x: x[0])
    recent = [rows[str(t)] for t in last]
    return dict(last=last, reliable=all(r["reliable"] for r in recent),
                strong=all(r["strong"] for r in recent), worst_pct=worst,
                worst_tick=tick, worst_direction=test,
                worst_joint_pct=min(100*r["both"]/r["total"] for r in recent))


def paired_targets():
    targets = []
    common = None
    for test in TESTS:
        y, controls = S.targets(test)
        if common is not None and not np.array_equal(common, controls["copy"]):
            raise ValueError("The histories end on different boards")
        common = controls["copy"]
        targets.append(y[:, :, S.VIEWS.index("plus7")])
    if np.any(targets[0] == targets[1]):
        raise ValueError("A cell has identical right and left targets")
    return targets


def checkpoint(folder, tick, targets, results):
    guesses, acquisition = [], {}
    key = f"forecast_{tick}"
    cells = np.broadcast_to(np.arange(16), (len(S.AGES), S.STARTS, 16))
    for test, truth in zip(TESTS, targets, strict=True):
        with np.load(folder / f"{test}_{key}.npz", allow_pickle=False) as f:
            page = f["pixels"][:, :, 6]
        answer, clear = S.F.decode(page, cells)
        guesses.append((answer, clear))
        current, initial, copy = (results[test][k]["plus7"]["external"] for k in (key, "forecast_0", "copy"))
        hit = answer == truth
        if (hit.size, int(hit.sum()), int((hit & clear).sum())) != (
                current["total"], current["correct"], current["clear_correct"]):
            raise ValueError(f"Inconsistent {test} forecast at {tick}")
        acquisition[test] = acquired(current, initial, copy)
    row = counts(*guesses, *targets)
    row.update(criteria(row, acquisition))
    row["ages"] = {str(i): counts(*[(a[i], c[i]) for a, c in guesses], *[y[i] for y in targets])
                   for i in S.AGES}
    return row


def tables(out):
    folder = out / "Run"
    info = json.loads((folder / "info.json").read_text())
    saves, directions = info["saves"], info["directions"]
    if info["mode"] != "Pixels" or info["tests"] != list(TESTS):
        raise ValueError("Expected Pixels forecasts in both directions")
    if (len(saves) < 2 or not isinstance(directions, str) or set(directions)-set("RL")
            or len(directions)*500 != saves[-1]):
        raise ValueError("Incomplete direction schedule or checkpoint list")
    report = S.tables(out)
    targets = paired_targets()
    rows = {}
    for tick in saves:
        row = checkpoint(folder, tick, targets, report["results"])
        rows[str(tick)] = row
        print(tick, "both", row["both"], "of", row["total"], "clear", row["both_clear"],
              "jointly correct pages", row["both_frames"], flush=True)
    result = dict(saves=saves, horizon=7, results=rows, decision=decision(saves, rows))
    S.F.archive(out / "pairs.json", result, False)
    print(result["decision"], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    tables(**vars(parser.parse_args()))
