"""F520. CPU tests for the objective, schedules and decision thresholds."""
import numpy as np
import torch
import recsa_distractors as train
import recsa_hitcheck as hits


def test_extra():
    k = torch.eye(4,requires_grad=True)
    q = k.detach().clone().requires_grad_()
    extra = k.detach().clone().requires_grad_()
    high = train.objective(k,q,extra)
    assert high>train.objective(k,q,-extra)
    high.backward()
    assert all(t.grad.diagonal().abs().min()>0 for t in (k,q,extra))
    assert abs(float(high.detach())-np.log(2)/2)<1.e-4


def test_boundaries():
    assert hits.checks()==5
    rows,draws,uniform = train.schedule(900)
    for block in np.split(rows.ravel(),2):
        np.testing.assert_array_equal(np.sort(block),np.arange(131072))
    assert np.all(np.diff(np.sort(draws,1),axis=1)>0)
    assert uniform.shape==rows.shape and uniform.min()==0 and uniform.max()==511


if __name__=='__main__':
    test_extra()
    test_boundaries()
    print('F520 unit checks passed')
