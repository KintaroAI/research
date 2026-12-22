import numpy as np
import pytest
from aligned_inputs import select, SEED
import tempo_inputs


def test_two_views_and_fallback():
    x = np.arange(15).reshape(5,3)
    flags = np.array([False,True,False,False,True])
    raw,aligned = select(x,x+3,flags)
    np.testing.assert_array_equal(raw,x)
    np.testing.assert_array_equal(aligned[~flags],x[~flags])
    np.testing.assert_array_equal(aligned[flags],x[flags]+3)
    assert not np.shares_memory(x,aligned)


def test_evidence_must_correspond_to_examples():
    with pytest.raises((AssertionError,ValueError,RuntimeError)):
        select(np.eye(2),np.eye(2),np.ones(3,bool))


def test_fresh_stream_uses_other_content():
    x = np.random.default_rng(SEED).permutation(16)
    assert not (tempo_inputs.sample_boards()==x).all(1).any()
