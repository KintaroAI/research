"""Command adapter invariants on synthetic inputs. No world training."""
import numpy as np
import torch

import navadapter as exp


def test_lamps_are_measured_without_threshold_or_centering():
    states = np.array([[0, 7, 1 << 2], [4, 26, 1 << 12]])
    frames = np.stack([exp.base.game.frame(states[0]), exp.prior.marked(states[1])])
    frames[0, 4:8, 8:16] = 100
    expected = np.array([[74, 48, 48, 48, 48], [48, 48, 225, 225, 48]], np.float32)/255.
    np.testing.assert_array_equal(exp.lamps(frames), expected)


def test_raw_light_changes_can_alter_original_mapping():
    net = exp.Adapter()
    assert sum(p.numel() for p in net.parameters()) == 80
    cues = torch.tensor([[48, 48, 48, 48, 48], [48, 48, 225, 225, 48]])/255.
    identity = torch.eye(4).expand(2, -1, -1)
    torch.testing.assert_close(net(cues), identity)
    with torch.no_grad():
        net.weight[2, 2, 3] = 2
        assert net(cues).argmax(-1).tolist() == [[0, 1, 2, 3], [0, 1, 3, 3]]
        net.weight[2, 2, 3] = 6
        assert net(cues)[0, 2].argmax() == 3


def test_gradient_flows_to_adapter_through_frozen_network():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(493)
        net = exp.dyn.Dynamics(width=8).requires_grad_(False)
        torch.nn.init.normal_(net.layers[-1].weight, std=.03)
        roots = torch.randn(4, 64, 4, 4)*.1
        adapter = exp.Adapter()
        a = torch.arange(4)
        mat = adapter(torch.rand(4, 5))
        predicted = exp.continuous(net, roots, mat[a, a])
        torch.testing.assert_close(predicted, net(roots, a), rtol=0, atol=0)
        predicted.square().mean().backward()
        assert (adapter.weight.grad.abs().sum((0, 2)) > 0).all()
        assert all(p.grad is None for p in net.parameters())


def test_deployment_uses_external_indices_and_reorders_only_predictor():
    class Echo(torch.nn.Module):
        def forward(self, z, a):
            return a

    perm = torch.tensor([0, 1, 3, 2])
    routes = exp.Routed(Echo(), perm)
    commands = torch.tensor([2, 3, 1, 0])
    assert routes(None, commands).tolist() == [3, 2, 1, 0]
    assert commands.tolist() == [2, 3, 1, 0]
