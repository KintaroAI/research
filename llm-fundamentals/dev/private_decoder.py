"""F00062. Each selected row holds a complete tiny causal language model."""
import torch
from torch import nn
from torch.nn import functional as F

import independent_mlp as f42


WIDTH, LENGTH, VOCAB, FF = 16, 8, 27, 52
PARTS = (27*16, 8*16, 16, 16, 48*16, 48, 16*16, 16,
         16, 16, 52*16, 52, 16*52, 16, 16, 16, 27*16, 27)
PARAMS = sum(PARTS)
assert PARAMS == 3935


def initial(seed=2742):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        kw = dict(device='cpu', dtype=torch.float32)
        parts = [
            nn.Embedding(VOCAB,WIDTH,**kw), nn.Embedding(LENGTH,WIDTH,**kw),
            nn.LayerNorm(WIDTH,**kw), nn.Linear(WIDTH,3*WIDTH,**kw), nn.Linear(WIDTH,WIDTH,**kw),
            nn.LayerNorm(WIDTH,**kw), nn.Linear(WIDTH,FF,**kw), nn.Linear(FF,WIDTH,**kw),
            nn.LayerNorm(WIDTH,**kw), nn.Linear(WIDTH,VOCAB,**kw),
        ]
        values = [p.detach().flatten() for layer in parts for p in layer.parameters()]
        assert tuple(map(len,values)) == PARTS
        return torch.cat(values)


def norm(x, scale, bias):
    return F.layer_norm(x, (WIDTH,)) * scale[:,None,:] + bias[:,None,:]


def affine(x, weight, bias):
    matrix = weight.view(len(x),bias.size(1),x.size(-1))
    return torch.bmm(x, matrix.transpose(1,2)) + bias[:,None,:]


def forward(rows, x):
    """Last position of one pre-LN causal block. No earlier query can affect its result."""
    (token, pos, a, b, w, c, out, d, g, h, up, j, down, k, m, n, head, z) = rows.split(PARTS,1)
    idx = x.unsqueeze(-1).expand(-1,-1,WIDTH)
    state = token.view(-1,VOCAB,WIDTH).gather(1,idx) + pos.view(-1,LENGTH,WIDTH)
    seq = norm(state,a,b)
    q = affine(seq[:,-1:], w[:,:WIDTH*WIDTH], c[:,:WIDTH])
    key, value = affine(seq,w[:,WIDTH*WIDTH:],c[:,WIDTH:]).chunk(2,dim=-1)
    attention = torch.bmm(q, key.transpose(1,2)).mul(WIDTH**-.5).softmax(-1)
    state = state[:,-1:] + affine(torch.bmm(attention,value),out,d)
    hidden = F.gelu(affine(norm(state,g,h),up,j))
    state = state + affine(hidden,down,k)
    return affine(norm(state,m,n),head,z).squeeze(1)


class Bank(f42.Bank):
    """Keep F00042's tensorized Adam exactly, including numeric bias corrections."""
    def __init__(self, n, seed=2742, device='cuda'):
        if n < 1:
            raise ValueError('Expected at least one model')
        self.weights = initial(seed).to(device).repeat(n,1)
        self.m = torch.zeros_like(self.weights)
        self.v = torch.zeros_like(self.weights)
        self.steps = torch.zeros(n,device=device,dtype=torch.long)

    @torch.no_grad()
    def logits(self, x, ids):
        return forward(self.weights.index_select(0,ids),x)

    @torch.enable_grad()
    def step(self, x, y, ids):
        active, inverse, counts = torch.unique(ids, sorted=True, return_inverse=True, return_counts=True)
        rows = self.weights.index_select(0,active).requires_grad_(True)
        cost = F.cross_entropy(forward(rows.index_select(0,inverse),x),y,reduction='none')
        scale = counts.index_select(0,inverse).to(cost.dtype).reciprocal()
        grad, = torch.autograd.grad(cost,rows,grad_outputs=scale)
        self._adam(active, rows.detach(), grad)
        return cost.detach()
