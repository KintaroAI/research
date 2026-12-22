"""A routing comparison sees only the observed suffix errors."""
import numpy as np
import pytest
import torch

from suffix_model import costs
from suffix_scores import choices,decide


def test_two_error_channels_and_tie():
    x = np.array([[[0,0],[.1,.2],[.4,.1]],[[0,0],[.01,.2],[.1,.5]]])
    assert decide(x).tolist()==[0,1,0]
    x[1,2,1] = np.nan
    with pytest.raises(ValueError):
        decide(x)


def test_each_example_and_channel_independent():
    a = torch.zeros((3,2,4,4,4))
    b = torch.zeros((3,8,64,64))
    y = a.clone()
    y[1] = -2
    x = torch.zeros_like(b,dtype=torch.uint8)
    x[2] = 255
    actual = costs(y,b,a,x)
    torch.testing.assert_close(actual,torch.tensor([[0.,0.],[4.,0.],[0.,1.]]))


def test_shuffle_preserves_age_counts_and_label_swap():
    rng = np.random.default_rng(7)
    x = {k+"_loss":rng.random((2,n,2)) for k,n in (("A",896),("D",896),("Discs",1024))}
    arms = choices(x)
    totals = lambda name: sum(arms[name][k].reshape(7,128).sum(1) for k in ("A","D"))
    np.testing.assert_array_equal(totals("Suffix"),totals("Shuffled"))
    assert arms["Suffix"]["Discs"].sum()==arms["Shuffled"]["Discs"].sum()
    x["A_loss"],x["D_loss"] = x["D_loss"],x["A_loss"]
    new = choices(x)
    np.testing.assert_array_equal(new["Suffix"]["A"],arms["Suffix"]["D"])
    np.testing.assert_array_equal(new["Suffix"]["D"],arms["Suffix"]["A"])
    np.testing.assert_array_equal(new["Suffix"]["Discs"],arms["Suffix"]["Discs"])
