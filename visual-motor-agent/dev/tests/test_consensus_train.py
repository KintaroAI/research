import numpy as np
import pytest
import consensus_train as C


def test_no_early_example_or_replay():
    events = list(C.windows(np.arange(1,501)))
    assert len(events)==C.UPDATES==463
    assert all(x.shape==(1,32) for x in events)
    assert [x[0,-1] for x in events]==list(range(38,501))
    assert events[0][0,0]==7


def test_incomplete_movie():
    with pytest.raises(ValueError):
        list(C.windows(np.arange(499)))


def test_wrong_training_counts(monkeypatch):
    monkeypatch.setattr(C,"load",lambda out,arm:([0],dict(chosen=np.zeros(1632,np.uint8),counts=np.ones((1,3),int))))
    with pytest.raises(AssertionError):
        C.choices(None,"Seven")
