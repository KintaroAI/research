import numpy as np
import drift_run as R


def test_stream_starts_and_fallback():
    x = np.arange(50,dtype=float)[:,None]
    err = np.hstack((x,np.zeros_like(x)))
    views = dict(id=np.where(x.ravel()==47,0,-1),loss=np.array([[99.,0.]]),keys=np.array([[66.]]))
    for method in R.METHODS:
        codes,marks = R.proposals(method,47,x,err,views,60)
        assert codes.shape==(13,1)
        expected = np.arange(3.,16.)
        if method=="Aligned":
            expected[0] = 66.
        np.testing.assert_array_equal(codes[:,0],expected)
        np.testing.assert_array_equal(np.flatnonzero(marks),[] if method=="Live" else [0])
    np.testing.assert_array_equal(x[:,0],np.arange(50))


def test_excludes_every_transition_over_full_history():
    labels = np.repeat([0,1],40)
    chosen = np.full(43,1)
    assert R.pure38(labels,chosen,[1,0,2])==[[3,0,0],[3,0,0],[0,0,0]]


def test_combined_acceptance_and_simpler_choice():
    def row(n):
        return dict(passed=True,pure=[[100,n,0],[0,100,0],[0,0,100]])
    data = {c:[dict(Live=row(2),Probe=row(1),Aligned=row(0)) for _ in range(3)] for c in R.CLOCKS}
    assert R.criteria(data)["preferred"]=="Probe"
    data["Regular"][2]["Probe"]["passed"] = False
    assert R.criteria(data)["preferred"]=="Aligned"
    for r in data["Jitter"]:
        r["Live"] = row(0)
    assert R.criteria(data)["preferred"] is None
