"""A protected branch of the vm-00266 Budget model and a one-example-group selector."""
import torch
from torch import nn
from torch.nn import functional as F

from loop_model import Adam, BRANCHES


def available(trace):
    """Statistics from the last 1,024 calibration updates. No images are replayed."""
    tail = trace[-1024:]
    idle = (~tail[:, 6:10].bool().any(0)).nonzero().flatten()
    if not len(idle):
        raise ValueError("No unused branch")
    return int(idle[0]), float(tail[:, :2].sum(1).mean())


def valid(z, length):
    return torch.arange(z.shape[1], device=z.device)[None] >= (z.shape[1]-length[:, None])


@torch.no_grad()
def recruit(z, length, loss, baseline):
    """Find a repeated clip across the first batch without requiring temporal alignment.

    Use the observed code that minimizes the worst nearest-neighbour distance to
    the four histories. Require a gap to all runner-up clips. Distances are RMS.
    """
    z, length = z.cpu(), length.cpu()
    mask = valid(z, length)
    flat = z.flatten(2)
    dist = (flat[mask][:, None, None]-flat).square().mean(-1).sqrt()
    best, index = dist.masked_fill(~mask, torch.inf).topk(2, dim=2, largest=False)
    row = int(best[:, :, 0].amax(1).argmin())
    radius = float(best[row, :, 0].max())
    runner = float(best[row, :, 1].min())
    # Allow a quarter of the distance to the nearest competing clip.
    threshold = runner/4
    return dict(code=z[mask][row].clone(), loss=loss, baseline=baseline,
                enabled=bool(loss > 4*baseline and radius < threshold),
                radius=radius, runner=runner, threshold=threshold,
                positions=(index[row, :, 0]+length-z.shape[1]).tolist())


def matches(key, z, length):
    """Latch a detection anywhere in the valid clips. No access to pixel targets."""
    if not key["enabled"]:
        return torch.zeros(len(z), dtype=torch.bool, device=z.device)
    d = (z-key["code"].to(z.device)).square().mean((-1, -2))
    return ((d < key["threshold"]**2) & valid(z, length)).any(1)


@torch.no_grad()
def features(net, batch):
    """Pass through exactly the inputs to a vm-00266 Budget correction."""
    z = batch["z"]
    state, _ = net.remember(z, batch["length"], off=True)
    trace = 1.5*F.layer_norm(state, (32,))
    clock = (batch["clock"][..., None] == net.ticks).flatten(1).float()
    timing = clock[:, None].expand(-1, 16, -1)*3.
    x = torch.cat([batch["p"], z[:, -1], timing, trace], -1)
    change = batch["h"].reshape(-1, 192) @ net.head + net.offset
    return dict(x=x, p=batch["p"], change=change.view_as(batch["p"]))


class Reserve(nn.Module):
    """Expose only the correction tensors to the existing masked Adam."""
    sparse = True

    def __init__(self, net, slot):
        super().__init__()
        self.slot = slot
        for name in BRANCHES:
            self.register_parameter(name, getattr(net, name).requires_grad_(True))
        self.register_buffer("one", (net.ids == slot)[None, None].float())

    def optimizer(self, parent):
        opt = Adam(self)
        # Share state by reference so the original checkpoint contains all
        # frozen values and the updated slices, including the inherited clock.
        opt.state = {k: parent.state[k] for k in BRANCHES}
        return opt

    def forward(self, batch):
        i = self.slot
        hidden = F.silu(batch["x"] @ self.up[i]+self.bias[i])
        return batch["p"] + hidden @ self.down[i] + batch["change"]
