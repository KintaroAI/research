"""Capacity decisions, protection and fixed-base prediction."""
import numpy as np
import pytest

from cede_route import advance, candidate, reader, R


def state():
    return (np.eye(5, dtype=np.float32)[:4]*50,np.full(4,50),np.array([0,0,50,50]),
            np.array([0,0,1,2],np.uint8),np.full(31,3,np.uint8))


@pytest.mark.parametrize("arm",["Full","Cede"])
def test_decline_or_reclaim_and_preserve_established_keys(monkeypatch,arm):
    # Three ticks of seen input. Then an interruption within the request period,
    # followed by a sustained novel input. Only the current signature is adopted.
    codes = [3]*3+[4]*31+[2]+[4]*32+[0]
    flags = np.array(codes)>=2
    monkeypatch.setattr(R,"batches",lambda x,n:[(0,np.eye(5)[codes])])
    result = advance(arm,None,flags,state(),[0,len(codes)])
    np.testing.assert_array_equal(result["writes"][:3],[2,2,2])
    assert np.all(result["writes"][3:-2]==3)
    if arm=="Cede":
        np.testing.assert_array_equal(np.flatnonzero(result["cede"]),[66])
        np.testing.assert_array_equal(result["mapping"][-1],[3,0,1,2])
        np.testing.assert_array_equal(result["counts"][-1],[100,1,51,53])
        np.testing.assert_array_equal(result["writes"][-2:],[0,3])
        np.testing.assert_array_equal(result["sums"][-1,1],[0,0,0,0,1])
    else:
        assert not result["cede"].any()
        np.testing.assert_array_equal(result["counts"][-1],[51,50,51,53])


def test_no_private_slot_solely_for_familiar_keys():
    _,counts,high,mapping,_ = state()
    high[1] = 50
    assert candidate(counts,high,mapping) is None


def test_uncertain_read_yields_to_immutable_familiar_destination():
    sums,counts,high,mapping,_ = state()
    mapping[:2] = 3
    queries = np.array([[0,0,.6,0,.8],[0,0,0,1,0]])
    np.testing.assert_array_equal(reader(sums,counts,high,mapping,queries),[3,2])
