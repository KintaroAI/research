import pytest

import isolate_media as M


def test_separation_uses_all_three_inequalities():
    assert M.isolate(.5,.25)
    assert not M.isolate(.49,.1)
    assert not M.isolate(1,.5)
    assert not M.isolate(.75,.4)


def test_regression_respects_the_prior_path():
    first = dict(last=44,agreement=.8,required=.97,cosine=.7,accepted=False,original=False)
    last = dict(last=76,agreement=.98,required=.97,cosine=.8,accepted=True,original=True)
    assert M.opportunity([first,last])==(76,False)
    new = dict(first,cosine=.3,accepted=True)
    assert M.opportunity([new])==(44,True)
    with pytest.raises(ValueError):
        M.opportunity([new,last])


def test_inconsistent_approval_is_rejected():
    with pytest.raises(ValueError):
        M.opportunity([dict(last=44,agreement=.8,required=.97,cosine=.2,accepted=False,original=False)])
