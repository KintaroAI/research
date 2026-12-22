from types import SimpleNamespace

import numpy as np
import pytest

import decoy_media as M


def test_compare_by_f_frames_and_exclude_padding():
    assert [M.exposures(t) for t in M.TICKS]==[0,0,244,500,2744,5744,6000]
    with pytest.raises(ValueError):
        M.exposures(6257)


def test_pure_and_crossing_windows_are_disjoint_and_exhaustive():
    phases = [np.arange(a,b) for _,a,b in M.PHASES]
    assert list(map(len,phases))==[31,225,31,5969]
    np.testing.assert_array_equal(np.concatenate(phases),np.arange(M.LENGTH))


def test_query_write_and_confirmation_use_distinct_fields():
    tr = SimpleNamespace(keys=np.array([1,2,2,4,4,4,255]),writes=np.array([0,1,4,3,3,4,4]),
                         status=np.array([M.B.LOST,M.B.KEPT,M.B.SKIP,M.B.KEPT,M.B.LIVE,M.B.SKIP,M.B.SKIP]))
    assert M.counts(tr,0,7)==(2,3,1,2,1,1)
    assert M.counts(tr,3,7)==(0,3,0,2,1,0)


def test_opening_on_last_shuffle_tick_is_early():
    tr = SimpleNamespace(when=256,parent=1)
    assert "before F" in M.status(tr)
    tr.when = 257
    assert "before F" not in M.status(tr)
    tr.when = None
    assert M.status(tr).startswith("No new")
