import torch
from stream_model import new_state, routes_for, scan


def examples(markers):
    z = torch.zeros(len(markers), 4, 1, 1)
    z[:, 1, 0, 0] = torch.tensor(markers)
    z[:, 2:, 0, 0] = 15+torch.arange(2*len(z)).reshape(-1, 2).float()
    return z, torch.full((len(z),), 3)


def test_discovery_and_future_matches():
    z, length = examples([1]*4+[10]*4+[1, 10])
    loss = torch.ones(len(z))
    c = scan(z, length, loss, .1, [0, 3])
    assert c["route"].tolist() == [-1]*8+[0, 3]
    assert c["event"].tolist() == [-1]*3+[0]+[-1]*3+[3,-1,-1]
    assert c["learnslot"].tolist() == [0]*4+[3]*4+[0,3]
    assert routes_for(c["keys"], z, length, 3).tolist() == [-1]*10
    assert routes_for(c["keys"], z, length, 4).tolist() == [0]*4+[-1]*4+[0,-1]
    for end in range(1, len(z)+1):
        prefix = scan(z[:end], length[:end], loss[:end], .1, [0, 3])
        for key in ("route", "event"):
            assert torch.equal(prefix[key], c[key][:end])


def test_error_gating_and_interruptions():
    z, length = examples([1]*4+[10]*3+[1]+[10]*3)
    loss = torch.ones(len(z))
    assert not scan(z, length, loss, .25, [0])["keys"]
    c = scan(z, length, loss, .1, [0,3])
    assert len(c["keys"]) == 1 and c["route"][7] == 0
    z[:, 2] = 7
    z[:, 1, 0, 0] = torch.arange(len(z))
    assert not scan(z, length, loss, .1, [0])["keys"]


def test_both_states_are_trainable():
    for seed in (None, torch.full((16,32), .3)):
        initial = new_state(seed, "cpu")
        start = initial.value()
        torch.testing.assert_close(start, torch.zeros_like(start) if seed is None else seed)
        start.sum().backward()
        initial.step()
        assert torch.all(initial.value() < start) and initial.learn[-1] == 1
