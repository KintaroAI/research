import pytest
import torch
import revisit_verify as V


@pytest.mark.parametrize('arm',V.R.ARMS[:-1])
def test_segments(arm):
    plan,times = V.R.schedule(arm)
    intervals = list(V.segments(arm))
    assert [t for t,_,_ in intervals] == times[:-1]
    for start,end,compare in intervals:
        rules = [w for w,_ in plan[start//500:end//500]]
        if rules[0] == "Discs":
            assert rules == ["Discs"] * (1 if arm == "HalfReplay" else 2)
        else:
            assert rules == [rules[0]]
        assert compare == (end in times)


def test_comparison_is_exact():
    x=torch.tensor([0.,1.],dtype=torch.float64)
    V.equal(x,x)
    with pytest.raises(AssertionError):
        V.equal(x,x+1.e-14)
