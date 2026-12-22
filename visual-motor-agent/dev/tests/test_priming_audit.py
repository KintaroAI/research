"""Check that idle slots, moment estimates and clocks are all audited."""
import copy

import pytest
import torch

import priming_audit as A


def state():
    m = A.Branches("cpu")
    return dict(model=m.state_dict(), adam=A.Adam(m).state)


def test_masked_clock_and_idle_moment():
    start = state()
    end = copy.deepcopy(start)
    votes = torch.tensor([[1., 1., 0., 0.], [0., 1., 1., 0.]])
    for k in A.BRANCH:
        end["adam"][k][2].flatten().copy_(votes.sum(0))
        end["model"][k][0].add_(1.)
    for k in A.HEAD:
        end["adam"][k][2].fill_(2.)
    A.compare(start, end, "UniformMasked", 2, votes)
    with pytest.raises(ValueError, match="clock"):
        A.compare(start, end, "Uniform", 2, votes)
    end["adam"]["down"][1][3].fill_(.1)
    with pytest.raises(ValueError, match="down frozen"):
        A.compare(start, end, "UniformMasked", 2, votes)


def test_fork_and_router_freeze():
    start = state()
    end = copy.deepcopy(start)
    votes = torch.zeros((0, 4))
    A.compare(start, end, "Gated", 0, votes)
    end["adam"]["head"][0].add_(1.)
    with pytest.raises(ValueError, match="head frozen"):
        A.compare(start, end, "Gated", 0, votes)
    end = copy.deepcopy(start)
    end["model"]["sense.weight"].neg_()
    with pytest.raises(ValueError, match="sense.weight frozen"):
        A.compare(start, end, "Uniform", 0, votes)


def test_trace_checks_distinguish_uniform_and_gated():
    t = torch.tensor([[.1,.1,.25,.25,.25,.25,1.,1.,0.,0.]])
    A.trace_check(t, "UniformMasked", 1)
    t[0, 2:6] = torch.tensor([.1,.2,.3,.4])
    with pytest.raises(ValueError, match="selection"):
        A.trace_check(t, "GatedMasked", 1)
    with pytest.raises(ValueError, match="mixture"):
        A.trace_check(t, "Uniform", 1)
    t[0, 6:] = torch.tensor([0.,0.,1.,1.])
    A.trace_check(t, "GatedMasked", 1)
    t[0, 0] = torch.nan
    with pytest.raises(ValueError, match="trace"):
        A.trace_check(t, "GatedMasked", 1)
