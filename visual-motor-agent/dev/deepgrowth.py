"""Task 00429. Double a trained predictor by inserting six residual identities."""
import torch
from torch import nn

from latent_wm import Block
from priming_audit import require
from salience import WIDTH

SEED = 42901
TICKS = (0, 1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 64, 128, 256, 500, 10000, 100000, 200000)
EXTRA = (12, 20, 24, 28, 64, 128, 256)
PREFIX = WIDTH - 384  # the predictor's final affine normalization stays last


class IdentityBlock(Block):
    """Same pre-norm forward path. Both residual branches contribute zero at insertion."""
    def __init__(self, hidden, bias):
        nn.Module.__init__(self)
        self.n1, self.n2, self.heads = nn.LayerNorm(192), nn.LayerNorm(192), 4
        self.qkv = nn.Linear(192, 576, bias=bias)
        self.proj = nn.Linear(192, 192, bias=bias)
        self.mlp = nn.Sequential(nn.Linear(192, hidden, bias=bias), nn.GELU(),
                                 nn.Linear(hidden, 192, bias=bias))
        for layer in (self.proj, self.mlp[2]):
            for p in layer.parameters():
                nn.init.zeros_(p)


def extend(net, device):
    old = dict(net.named_parameters())
    require(len(net.blocks) == 6 and sum(p.numel() for p in old.values()) == WIDTH
            and list(old)[-2:] == ["norm.weight", "norm.bias"]
            and net.norm.weight.numel() == 192, "Expected vm-00411 predictor")
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(SEED).get_state())
        for i in range(6):
            net.blocks.append(IdentityBlock(800 if i < 2 else 776, i < 2).to(device))
    net.train(net.training)
    require(sum(p.numel() for p in net.parameters()) == 2*WIDTH
            and all(p is net.get_parameter(k) for k, p in old.items()),
            "Wrong size or replaced an existing parameter")
    return net


def original(x):
    """Remove the new blocks from a flat parameter vector or Adam buffer."""
    require(x.numel() == 2*WIDTH, "Expected a doubled vector")
    return torch.cat((x[:PREFIX], x[PREFIX+WIDTH:]))


def transfer(learner, saved, names):
    """Transfer state by original parameter name. Leave new moments and clocks at zero."""
    opt = learner.opt
    params = dict(learner.net.named_parameters())
    require(list(names) == [k for k in params if k in names] and
            sum(params[k].numel() for k in names) == WIDTH, "Wrong original parameter order")
    require(saved["steps"].item() == 100000, "Wrong optimizer checkpoint")
    source = {k: torch.from_numpy(saved[k]).to(opt.weights.device) for k in ("weights", "m", "v")}
    old = start = 0
    for key, p in params.items():
        end = start+p.numel()
        if key in names:
            for field, data in source.items():
                getattr(opt, field)[start:end].copy_(data[old:old+p.numel()])
            opt.steps[start:end].fill_(100000)
            opt.mask[start:end].fill_(True)
            old += p.numel()
        start = end
    require(old == WIDTH and start == len(opt.weights), "Incomplete transfer")
    for field, data in source.items():
        x = getattr(opt, field)
        require(torch.equal(data, original(x) if start > WIDTH else x), "Changed "+field)
