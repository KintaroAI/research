"""The trainable initial state must receive gradients through a frozen GRU."""
import torch
from torch import nn
from torch.nn import functional as F

from loop_model import Loop
from reset_model import states
from start_model import Initial, carry


def test_frozen_gradient_and_padding():
    net = Loop("Budget", "cpu").requires_grad_(False)
    gen = torch.Generator().manual_seed(284)
    z = torch.randn(4, 11, 16, 64, generator=gen)
    length = torch.tensor([6, 7, 9, 11])
    first = z.shape[1]-length
    marker = torch.randn(16, 64, generator=gen)
    z[torch.arange(4), first] = marker
    key = dict(enabled=True, threshold=.1, code=marker)
    start = torch.randn(16, 32, generator=gen, requires_grad=True)
    actual = carry(net, z, length, start)
    expected = states(net, z, length, key, start.detach())[1]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    # Use the library GRU cell on individual unpadded suffixes as the reference.
    cell = nn.GRUCell(64,32).requires_grad_(False)
    cell.weight_ih.copy_(net.input_gate.weight)
    cell.bias_ih.copy_(net.input_gate.bias)
    cell.bias_ih[32:64] += 1.
    cell.weight_hh.copy_(net.state_gate.weight)
    cell.bias_hh.zero_()
    ref = start.detach().clone().requires_grad_()
    final = []
    for row, opening in zip(z, first, strict=True):
        h = ref
        for clip in row[opening+1:]:
            h = cell(F.layer_norm(clip, (64,)), h)
        final.append(h)
    target = torch.stack(final)
    torch.testing.assert_close(actual, target)
    target.square().mean().backward()
    actual.square().mean().backward()
    torch.testing.assert_close(start.grad, ref.grad, rtol=1.e-4, atol=1.e-8)
    assert start.grad.norm() > 0 and all(p.grad is None for p in net.parameters())
    z[torch.arange(11)[None] <= first[:,None]] = -20.
    assert torch.equal(actual, carry(net, z, length, start))


def test_only_learned_uses_an_optimizer():
    bank = {"states":torch.ones(2,16,32)*.4, "selected":1}
    learned = Initial("Learned", None, "cpu")
    zero = Initial("Zero", None, "cpu")
    retrieved = Initial("Retrieved", bank, "cpu")
    assert torch.equal(learned.value(), zero.value())
    assert zero.learn is None and retrieved.learn is None
    ref = torch.zeros_like(zero.value(), requires_grad=True)
    opt = torch.optim.Adam([ref], lr=.003)
    for factor in [1., -2., .7]:
        opt.zero_grad(set_to_none=True)
        learned.learn[0].grad = None
        (ref.tanh()-factor).square().mean().backward()
        (learned.value()-factor).square().mean().backward()
        opt.step()
        learned.step()
        zero.step()
        retrieved.step()
        torch.testing.assert_close(learned.value(), ref.tanh(), atol=1.e-6, rtol=0)
    assert not zero.value().any()
    assert torch.equal(retrieved.value(), bank["states"][1])
    assert float(learned.learn[-1]) == 3.
