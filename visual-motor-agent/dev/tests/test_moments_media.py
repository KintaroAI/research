from types import SimpleNamespace

import numpy as np
import pytest

import moments_media as M


def test_first_step_uses_parent_and_child_only():
    values = np.array([[200,300],[1,3],[-80,70],[4,-1]],np.float32)
    assert M.displacement(values)==(5,4)
    with pytest.raises(ValueError):
        M.displacement(values[:3])


def test_contrasts_are_paired_permanent_signed_and_conditional():
    runs = []
    for name,score in zip(M.NAMES,(24,19,64,64.125),strict=True):
        scores = {(250,"permanent_"):dict(Key=dict(pct=dict(DF=score,F_conflict=1))),
                  (250,""):dict(Key=dict(pct=dict(DF=10)))}
        runs.append(SimpleNamespace(name=name,scores=scores))
    assert M.NAMES==("Values","Clock","Scale","Full")
    np.testing.assert_array_equal(M.contrasts(runs),[-5,45,.125])
    with pytest.raises(ValueError):
        M.contrasts(runs[::-1])


def test_requires_both_intermediates_and_the_complete_schedule():
    with pytest.raises(ValueError):
        M.read(None,None,None,None,None,arms=["Scale"])
    with pytest.raises(ValueError):
        M.read(None,None,None,None,None,ticks=(0,250,6000))
