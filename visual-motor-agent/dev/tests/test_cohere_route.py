import numpy as np
import pytest

from cohere_route import Agreement


def test_rejected_block_does_not_carry_over():
    a = Agreement(2)
    parent = np.array([9.,0.],np.float32)
    for i in range(32):
        a.record(np.eye(2)[i%2])
    agreement,required = a.compare(parent,10)
    assert agreement<required and required==.9
    assert not a.buffer.any() and a.length==0
    for i in range(32):
        a.record(np.eye(2)[0])
    assert a.compare(parent,10)==(1.,.9)


def test_break_discards_incomplete_sum_and_requires_all_32():
    a = Agreement(4096)
    assert a.buffer.nbytes==16384
    for _ in range(31):
        a.record(np.ones(4096))
    with pytest.raises((AssertionError,RuntimeError,ValueError),match="Incomplete"):
        a.compare(a.buffer,31)
    a.clear()
    assert a.length==0 and not a.buffer.any()
