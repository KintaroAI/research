import numpy as np
import pytest

import balance_onset as O


def test_counterfactual_pairs():
    targets = {key:v[1]["correct"] for key,v in O.C.targets().items()}
    pages = {}
    for key in ("A","D"):
        answer = O.B.data.exam(key)["future"][:,:,6]
        pages[key] = O.B.data.render(answer.reshape(-1,16)).reshape(7,128,64,64)
    scores=O.read(pages,targets)
    assert scores==dict(A=14336,D=14336,total=14336,different=13349,both=13349)
    scores=O.read(dict.fromkeys(("A","D"),pages["D"]),targets)
    assert scores["both"]==0 and scores["A"]==987 and scores["D"]==14336
    with pytest.raises(ValueError):
        O.read({"A":pages["A"][:1]},targets)
