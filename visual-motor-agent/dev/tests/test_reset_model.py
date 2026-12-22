"""Check the point of intervention against independent torch GRUCell steps."""
import torch
from torch import nn
from torch.nn import functional as F

from loop_model import Loop
from reserve_model import features, matches
from reset_model import opening, reset_features, states


def fixture():
    gen = torch.Generator().manual_seed(283)
    z = torch.randn(5, 11, 16, 64, generator=gen)
    length = torch.tensor([6, 7, 8, 9, 11])
    code = torch.randn(16, 64, generator=gen)
    donor = torch.randn(16, 32, generator=gen).tanh()
    z[0, 5] = z[4, 0] = code               # opening detections
    z[1, 3] = code                          # left padding
    z[2, 4] = code                          # later cue
    key = dict(enabled=True, code=code, threshold=.1)
    return Loop("Budget", "cpu"), z, length, key, donor


def test_lookup_must_be_causal():
    _, z, length, key, _ = fixture()
    assert opening(key, z, length).tolist() == [True, False, False, False, True]
    assert matches(key, z, length).tolist() == [True, False, True, False, True]


@torch.no_grad()
def test_override_after_marker_with_independent_cell():
    net, z, length, key, donor = fixture()
    cell = nn.GRUCell(64, 32)
    cell.weight_ih.copy_(net.input_gate.weight)
    cell.bias_ih.copy_(net.input_gate.bias)
    cell.bias_ih[32:64] += 1
    cell.weight_hh.copy_(net.state_gate.weight)
    cell.bias_hh.zero_()
    cue, final = states(net, z, length, key, donor)
    old = net.remember(z, length, off=True)[0]
    assert torch.equal(old[1:4], final[1:4])
    for row, n in enumerate(length.tolist()):
        h = torch.zeros_like(donor)
        for i,x in enumerate(z[row, -n:]):
            if i == 0 and row in (0, 4):
                h = donor
            else:
                h = cell(F.layer_norm(x, (64,)), h)
            if i == 2:
                torch.testing.assert_close(h, cue[row])
        torch.testing.assert_close(h, final[row])
    z[:, -2:] *= -1
    edited, _ = states(net, z, length, key, donor)
    assert torch.equal(edited, cue)


def test_same_suffix_for_different_markers_and_no_nonmemory_edits():
    net, z, length, key, donor = fixture()
    z[0, 6:] = z[1, -5:]
    length[1] = 6
    first = z[1:2, 5:6]
    familiar = net.remember(first, torch.ones(1).long(), off=True)[0][0]
    cue, final = states(net, z, length, key, familiar)
    torch.testing.assert_close(final[0], final[1])
    torch.testing.assert_close(cue[0], cue[1])
    batch = dict(z=z, length=length, p=torch.zeros(5, 16, 128), h=torch.ones(5, 16, 384),
                 clock=torch.tensor([[2, 7]]*5), pixels=None, target=None)
    original = z.clone()
    a, b = features(net, batch), reset_features(net, batch, key, donor)
    assert torch.equal(z, original)
    assert torch.equal(a["p"], b["p"]) and torch.equal(a["change"], b["change"])
    assert torch.equal(a["x"][..., :-32], b["x"][..., :-32])
    assert torch.equal(a["x"][1:4], b["x"][1:4])
    assert not torch.equal(a["x"][0], b["x"][0])
    disabled = reset_features(net, batch, dict(key, enabled=False), donor)
    assert torch.equal(a["x"], disabled["x"])
