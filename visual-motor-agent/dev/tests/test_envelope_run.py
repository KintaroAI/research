import numpy as np
from envelope_run import marks,verdict


def test_marks_use_actual_error_only():
    x = np.array([[[.125,.0],[0,0]],[[.120,.01],[1,1]]])
    assert marks(x,.125).tolist()==[False,True]


def test_qualification():
    results = [[ [dict(correct=1630,passed=True) for _ in range(3)] for _ in range(6)] for _ in range(3)]
    assert verdict(results)["advance"]
    results[-1][3][0]["correct"] = 1629
    assert not verdict(results)["advance"]
    assert verdict(results)["qualified"]["Absolute"]
