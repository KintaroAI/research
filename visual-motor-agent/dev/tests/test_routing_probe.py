"""Sanity checks of the vm-00263 frozen forecast diagnostic."""
import numpy as np
import pytest

import routing_probe as R


def board(values):
    return np.repeat(np.repeat(np.uint8(values).reshape(4, 4), 16, 0), 16, 1)


def context(indices, age):
    a = np.arange(16)
    rows = [a]
    for _ in range(3):
        rows.append(rows[-1][indices])
    frames = np.repeat([board(x) for x in rows], [9-age, 7, 7, age+1], axis=0)
    return frames


def test_direction_state_and_prior():
    ids = np.array([4, 2, 0, 6, 11, 14, 1, 13, 7, 8, 5, 9, 3, 10, 15, 12])
    for age in range(7):
        x = context(ids, age)
        z = x.reshape(6, 4, 64, 64)[:, -1, None, ::16, ::16].repeat(64, axis=1)
        r = R.extract(x, z)
        assert r.age == age and r.interval == 7
        assert not r.mismatch.any() and r.reverse.sum() > 0
        np.testing.assert_array_equal(r.indices, ids)
        np.testing.assert_array_equal(r.code[0], ids)
        x[-age-1:] = 200
        surprised = R.extract(x)
        np.testing.assert_array_equal(surprised.indices, ids)
        assert surprised.mismatch.sum() > 0
    assert R.summarize([r, None])["supported"] == 1


def test_ambiguous_and_static():
    static = np.zeros((24, 64, 64), np.uint8)
    assert R.extract(static) is None
    static[-2:] = 10
    assert R.extract(static) is None
    static[-1, :16, :16] = 11
    r = R.extract(static)
    assert not r.unique.any()
    summary = R.summarize([r])
    assert summary["changed"] == 1 and summary["unique_changed"] == 0
    assert summary["copy_sse"] == 256
    with pytest.raises(ValueError):
        R.extract(static[:-1])


def test_joint_horizons_on_same_target():
    raw = {k: R.cross_data.exam(k) for k in R.RULES}
    pages = {k: R.cross_data.render(d["future"][0]) for k, d in raw.items()}
    targets = R.cross_scores.targets()
    result = R.timing(pages, targets)
    assert result["plus7"] == result["plus8"] == result["total"] == 1907
    assert result["gained"] == result["lost"] == 0
    pages["A"][:, 6] = R.cross_data.render(raw["A"]["history"][0, :, -1])
    result = R.timing(pages, targets)
    assert result["gained"] == 1907 and result["plus7"] == 0
    assert result["wrong_at_7"]["A"] == dict(misses=1907, copy=1907)
    assert result["wrong_at_7"]["D"]["misses"] == 0


def test_latest_full_clip_only():
    assert R.stable_clip(1, 7) is None
    assert R.stable_clip(1, 8) == 1
    assert R.stable_clip(3, 13) == 2
