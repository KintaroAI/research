import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import memory_roll as R


def test_two_resets_and_continuous_predictions():
    torch.manual_seed(12)
    m = R.M.Model(dict(memory="carry", tokens=16, window=32, block=8, clip=4, joint=1,
                       depth=4, d_model=32, layers=1, heads=2, wide=1)).eval()
    torch.nn.init.normal_(m.predictor.out.weight, std=.35)
    frames = torch.randint(256, (3, 64, 64, 64), dtype=torch.uint8)
    a = R.intervene(m, frames)
    ctx = m.context(frames)
    blank = (torch.zeros_like(ctx[0]), ctx[1], ctx[2])
    assert set(a) == set(R.ARMS)
    for name, c in (("", ctx), ("Reset", blank)):
        for i, gap in enumerate(R.P.GAPS):
            # Explicitly advance by one block. Reset is at onset, never on each step.
            prev = c
            for _ in range(gap//8):
                prev = m.advance(prev, m.predict(prev))
            torch.testing.assert_close(a[name+"Roll"][:, i], m.roll(prev, 8)[:, -1])
            torch.testing.assert_close(a[name+"Missing"][:, i], m.roll(m.advance_gap(c, gap), 8)[:, -1])
    assert (a["Roll"] != a["Missing"]).any()
    assert (a["Roll"] != a["ResetRoll"]).any()


def test_checks_reject_wrong_reference_and_gap():
    ref = dict(e=[0], s=[200], gaps=R.P.GAPS, kinds=["test"], dist=np.zeros((1, 1, 5)),
               found=np.ones((1, 1, 5), bool), sq=np.zeros((1, 5)))
    a = dict(ref)
    for arm in R.ARMS:
        for key in ("dist", "found", "sq"):
            a[arm+"_"+key] = ref[key].copy()
    R.validate(a, ref)
    for field, tick in (("Missing_sq", 1), ("ResetRoll_found", 0)):
        b = a[field].copy()
        b[..., tick] = 1-b[..., tick]
        with pytest.raises(AssertionError):
            R.validate(dict(a, **{field:b}), ref)


def test_summary_counts_missing_but_excludes_inactive_and_rechecks_decisions():
    import memory_roll_report as report
    d = np.array([[[np.nan], [0.], [1.], [5.]], [[3.], [0.], [1.], [0.]]])
    f = np.isfinite(d)
    f[0, 1] = False
    a = dict(kinds=np.array(["ball", "paddle"]), Roll_dist=d, Roll_found=f,
             Roll_sq=np.ones((4, 1))*4096, Roll_mean=np.ones((4, 1)))
    for check in (False, True):
        r = report.summarize(a, "Roll", check)
        assert r["accuracy"][0] == r["lost"][0] == 1/3
        assert r["other"][0] == .75 and r["rmse"][0] == 1
    values = {a+"_accuracy": np.full((4, 2, 6, 5), i*.1) for i, a in enumerate(R.ARMS)}
    values.update({a+"_n": np.full((4, 2, 6, 5), 250) for a in R.ARMS})
    tests = report.decisions(values)
    report.recount(values, tests)
    tests["Roll vs ResetRoll, +40"]["verdict"] = "ahead"
    with pytest.raises(AssertionError):
        report.recount(values, tests)
