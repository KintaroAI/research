"""Task 00174. Keep both training modes and the historical one-block run distinct."""
import json

import numpy as np
import pytest

import clip_eval as C
import clip_tables as T
import two_block_tables as B


def test_require_the_registered_feedback_mode(tmp_path):
    ref = dict(model={"block": 8}, online={"steps": 60000})
    for name, mode in (("Teacher", 2), ("Feed", 1)):
        run = tmp_path / (name + "_s1")
        run.mkdir()
        cfg = dict(ref, model=dict(block=8, clip=4, joint=1, two_blocks=mode))
        (run / "info.json").write_text(json.dumps(dict(seed=1, config=cfg)))
    steps, paths = C.check_runs(tmp_path, ref, 1, 160)
    assert steps == tuple(range(5000, 60001, 5000))
    assert [p.name for p in paths] == ["Feed_s1", "Teacher_s1"]
    (paths[1] / "info.json").write_text((paths[0] / "info.json").read_text())
    with pytest.raises(ValueError):
        C.check_runs(tmp_path, ref, 1, 160)


def test_legacy_clip_config_requires_single_block(tmp_path):
    ref = dict(model={}, online={"steps": 60000})
    for arm, mode in (("Four", {}), ("Eight", {"two_blocks": 0})):
        run = tmp_path / (arm + "_s1")
        run.mkdir()
        cfg = dict(model=dict(clip=4 if arm == "Four" else 8, joint=1, **mode), online={"steps": 240000})
        (run / "info.json").write_text(json.dumps(dict(seed=1, config=cfg)))
    steps, _ = C.check_runs(tmp_path, ref, 1, 159)
    assert steps == C.LONG_STEPS and ref["online"]["steps"] == 60000


def test_only_last_six_saves_for_both_decisions():
    data = {m: dict(food=np.zeros((4, 2, 12, 16)), food_centre=np.zeros((4, 2, 12, 5)))
            for m in ("Feed", "Teacher")}
    data["Teacher"]["food"][:, :, :6] = 1
    data["Feed"]["food"][:3, :, 6:, 15] = .04
    data["Teacher"]["food_centre"][:, :, 6:, 3] = .04
    data["Teacher"]["food"][:, :, 6, 7] = .2
    d = B.comparisons(data)
    assert d["food_16"][B.LABEL]["verdict"] == "ahead"
    assert d["food_8"][B.LABEL]["omissions"] == ["unresolved"] + ["behind"] * 5
    assert d["food_centre_8"][B.LABEL]["verdict"] == "behind"
    assert d["food_centre_16"][B.LABEL]["verdict"] == "unresolved"
    data["Feed"]["food"] = data["Feed"]["food"][:, :, :-1]
    with pytest.raises(ValueError):
        B.comparisons(data)


def test_retention_requires_the_same_disc_and_pools_by_denominator():
    seen = np.zeros((2, 256, 16), bool)
    assert np.isnan(T.retention(seen))
    seen[0, :4, 7] = True
    seen[0, 3:8, 15] = True
    seen[1, :4, 15] = True
    assert T.retention(seen) == .25
    food = np.zeros((3, 16))
    food[:, 7] = np.array([4, 1, 0]) / 512
    a = dict(food=food, retention=np.array([.25, 1., np.nan]))
    assert B.pooled(*B.joint_hits(a)) == pytest.approx(2/5)
    a["retention"][1] = np.nan
    with pytest.raises(ValueError):
        B.joint_hits(a)


def test_block_errors_pool_pixels_before_taking_roots():
    from two_block_pixels import block_rmse

    errors = np.zeros((3, 4, 2, 16))
    errors[..., 0, :8] = 8 * 64**2
    errors[..., 8:] = 9 * 64**2
    np.testing.assert_allclose(block_rmse(errors), [2, 3])
    with pytest.raises(ValueError):
        block_rmse(errors[..., :8])
    errors[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        block_rmse(errors)
