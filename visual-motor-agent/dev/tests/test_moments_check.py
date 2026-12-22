"""Check the three one-step contrasts and preservation of the parent state."""
import numpy as np
import pytest

import moments_check as M


def test_seed_adds_clock_then_scale_then_direction():
    v = np.array([1., 2., 3.], np.float32)
    moments = np.array([[.01, -.3, .4], [.25, .5, .125]], np.float32)
    parent = v, moments, np.int64(911264)
    for i, arm in enumerate(M.ORDER):
        values, copied, step = M.seed(arm, parent)
        assert step == (0 if i == 0 else 911264)
        np.testing.assert_array_equal(values, v, strict=True)
        assert not np.shares_memory(values, v) and not np.shares_memory(moments, copied)
        np.testing.assert_array_equal(copied[0], moments[0] if i == 3 else np.zeros_like(v), strict=True)
        np.testing.assert_array_equal(copied[1], moments[1] if i >= 2 else np.zeros_like(v), strict=True)
    with pytest.raises(ValueError, match="Unknown"):
        M.seed("Base", parent)


def test_first_step_is_relative_to_copied_parent_only():
    parent = np.array([10., -4.], np.float32), None, None
    bank = np.full((4, 2), 100., np.float32)
    bank[3] = [13., 0.]
    assert M.movement({44: (bank,)}, parent) == dict(first_l2=5., first_max=4.)


def test_condition_order_and_absolute_material_threshold():
    data = {}
    for arm, df in zip(M.ORDER, (20, 25, 19, 22), strict=True):
        rows = {str(t): dict(Key=dict(pct=dict(DF=40, F_common=90)),
                             ForcedF=dict(pct=dict(DF=40))) for t in M.I.TICKS}
        permanent = dict(rows)
        permanent["250"] = dict(Key=dict(pct=dict(DF=df, F_common=90-df)), ForcedF=dict(pct=dict(DF=df)))
        data[arm] = dict(rows=rows, permanent=permanent)
    contrasts = M.effects(data)
    assert tuple(contrasts) == ("Clock_minus_Values", "Scale_minus_Clock", "Full_minus_Scale")
    assert [v["change_250"] for v in contrasts.values()] == [5, -6, 3]
    assert [v["material"] for v in contrasts.values()] == [True, True, False]
    for effect in contrasts.values():
        assert effect["rows"]["250"]["DF"] == 0 and effect["permanent"]["0"]["forced_DF"] is None
        assert effect["permanent"]["250"]["F_common"] == -effect["change_250"]
