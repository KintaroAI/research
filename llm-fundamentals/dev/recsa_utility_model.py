"""F524. Train competing initial priors from the same evidence about a visible prefix."""
import numpy as np
import torch
from torch import nn

SEED = 5241
STEPS = 600
NAMES = ('Recent', 'Soft', 'Equal', 'Identity', 'Utility', 'Exchange', 'One')


def features(observed, reference, cosine):
    """No spelling, target, source address, bank, other support trial or future cost."""
    n = len(observed)
    assert observed.shape == (n, 2, 96) and reference.shape == (n, 64) and cosine.shape == (n, 2)
    price = observed.reshape(n, 2, 6, 16)
    versus = price[:, ::-1]-price
    gain = np.zeros_like(price)
    gain[:, :, 2:] = reference.reshape(n, 1, 4, 16)-price[:, :, 2:]
    return np.stack((price.mean(-1), price.max(-1), versus.sum(-1), versus.max(-1),
                     gain.sum(-1), gain.max(-1), np.broadcast_to(cosine[:, :, None], (n, 2, 6))), -1)


class Prior(nn.Module):
    """Apply the same small Transformer to both records and compare to a zero logit."""
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(7, 16)
        self.position = nn.Parameter(torch.randn(6, 16)*.05)
        self.attention = nn.MultiheadAttention(16, 2, dropout=0., batch_first=True)
        self.score = nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, x):
        z = self.project(x.flatten(0, 1))+self.position
        message, _ = self.attention(z, z, z, need_weights=True)
        candidate = self.score((z+message).mean(1)).reshape(-1, 2)
        mass = torch.cat((torch.zeros_like(candidate[:, :1]), candidate), 1).softmax(1)
        return .75*mass+mass.new_tensor([.25, 0., 0.])


def start():
    torch.manual_seed(SEED)
    return Prior().double()


def objective(name, w, y):
    if name == 'Identity':
        return -w.gather(1, y[:, None]).log().mean()
    assert name == 'Utility'
    # Subtract the recent log likelihood, constant w.r.t. parameters.
    relative = (y[:, :1]-y).sum(-1)*np.log(2)
    return -torch.logsumexp(w.log()+relative, 1).mean()


def schedule(n):
    rng = np.random.default_rng(SEED)
    assert n == 7680
    return np.stack([rng.permutation(n) for _ in range(10)]).reshape(STEPS, 128)


def step(name, model, opt, x, y, i):
    opt.zero_grad(set_to_none=True)
    lr = .0003+.00135*(1+np.cos(np.pi*i/(STEPS-1)))
    opt.param_groups[0]['lr'] = lr
    loss = objective(name, model(x), y)
    loss.backward()
    norm = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    assert torch.isfinite(loss).item() and norm > 0
    opt.step()
    return [lr, float(loss.detach()), float(norm)]


def fit(name, x, labels, order, pilot=False):
    model = start()
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.01)
    y = torch.as_tensor(labels)
    log = []
    for i, ids in enumerate(order[:1] if pilot else order):
        log.append(step(name, model, opt, x[ids], y[ids], i))
    return model.eval().requires_grad_(False), np.asarray(log)


def predict(model, x):
    with torch.no_grad():
        return torch.cat([model(z) for z in x.split(128)]).numpy()


def policies(rank, accepted, identity, utility):
    n = len(rank)
    row = np.arange(n)
    recent = np.zeros((n, 3))
    recent[:, 0] = 1.
    soft = np.zeros_like(recent)
    old = np.where(accepted, .75, .0625)
    soft[row, rank+1], soft[:, 0] = old, 1-old
    single = np.zeros_like(utility)
    single[:, 0] = utility[:, 0]
    single[row, 1+utility[:, 1:].argmax(1)] = utility[:, 1:].sum(1)
    return dict(Recent=recent, Soft=soft, Equal=np.full_like(recent, 1/3),
                Identity=identity, Utility=utility, Exchange=utility[:, [0, 2, 1]], One=single)


def issued(prior, cost):
    """Predict before incorporating each outcome. Only the initial prior is learned."""
    assert cost.shape == (len(prior), 3, 32) and np.isfinite(cost).all()
    np.testing.assert_allclose(prior.sum(1), 1., atol=1e-14, rtol=0)
    assert (prior >= 0).all()
    with np.errstate(divide='ignore'):
        weights = np.log2(prior)
    scores = []
    for actual in cost.transpose(2, 0, 1):
        joint = weights-actual
        logp = np.logaddexp2.reduce(joint, 1)
        scores.append(-logp)
        weights = joint-logp[:, None]
    return np.stack(scores, 1)
