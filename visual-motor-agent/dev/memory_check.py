"""Independent record and paired-decision checks for the missing-observation tests."""
import argparse
import json
from pathlib import Path

import numpy as np
import long_clip_check as C
import wm_measures as W


def scores(a, prefix):
    main = W.hold_summary(a[prefix+"dist"], a[prefix+"found"], a["kinds"])
    centre = W.hold_summary(a[prefix+"cdist"], a[prefix+"cfound"], a["kinds"])
    sq = a[prefix+"sq"]
    preference = np.sign(a[prefix+"other_sq"] - sq)
    return dict(food=main["food"]["held"], centre=centre["food"]["held"],
                poison=main["poison"]["held"], lost=main["food"]["lost"],
                rmse=[W.rmse(column, 256*4096) for column in sq.T],
                own=(1+preference.mean(0))/2, tie=(preference==0).mean(0))


def interventions(a):
    partner = a["partner"]
    original = a["clip_hash"]
    reset = a["reset_clip_hash"]
    np.testing.assert_array_equal(original[partner], a["swap_clip_hash"])
    np.testing.assert_array_equal(reset[partner], reset)
    np.testing.assert_array_equal(a["swap_sq"], a["other_sq"][partner, -2:])
    np.testing.assert_array_equal(a["reset_sq"], a["reset_other_sq"][partner])
    distinct = (original != original[partner]).any(-1)
    np.testing.assert_array_equal(distinct, a["pair_different"])
    return distinct.mean(0)


def check(out):
    with np.load(out / "probe.npz") as file:
        summary = dict(file)
    steps = tuple(range(70000, 120001, 10000))
    gaps = (0, 8, 16, 32, 64)
    np.testing.assert_array_equal(summary["steps"], steps)
    np.testing.assert_array_equal(summary["gaps"], gaps)
    for arm in ("Carry", "Recent", "Single"):
        for i, name in enumerate(C.EXAMS):
            for j in range(2):
                for k, t in enumerate(steps):
                    path = out / "probe" / name / f"{arm}_s{j+1}_{t}.npz"
                    with np.load(path) as file:
                        a = dict(file)
                    np.testing.assert_array_equal(a["s"][a["partner"]], a["s"])
                    np.testing.assert_array_equal(a["e"][a["partner"]], (a["e"] + 8) % 16)
                    np.testing.assert_array_equal(a["gaps"], gaps)
                    cuts = [("", (i, j, k))]
                    if arm != "Single" and k == 5:
                        distinct = interventions(a)
                        np.testing.assert_equal(distinct, summary[f"{arm}_different"][i, j])
                        cuts.extend([("swap_", (i, j)), ("reset_", (i, j))])
                    for prefix, idx in cuts:
                        for key, values in scores(a, prefix).items():
                            got = summary[arm + "_" + prefix + key][idx]
                            np.testing.assert_allclose(values, got, rtol=0, atol=1e-12, err_msg=str(path))
    decisions = json.loads((out / "probe_decisions.json").read_text())
    for other in ("Recent", "Single"):
        for field in ("food", "centre"):
            for i, gap in enumerate(gaps):
                saved = decisions[f"Carry minus {other} {field} gap {gap}"]
                a, b = [np.rint(summary[f"{m}_{field}"][..., i] * 512).astype(int) for m in ("Carry", other)]
                np.testing.assert_equal(saved["verdict"], C.verdict(a, b))
                np.testing.assert_equal(saved["omissions"], list(C.omissions(a, b, paired=True)))
                np.testing.assert_allclose(saved["delta"], (a-b).mean(2)/512, atol=1e-12, rtol=0)
                np.testing.assert_allclose(saved["mean"], (a-b).mean((0, 2))/512, atol=1e-12, rtol=0)
    print("Verified 144 probe records, swap and reset identities, 20 decisions and 120 omissions.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    check(p.parse_args().out)
