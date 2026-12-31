"""F468. Advance compact tree in one reusable CUDA graph per carry depth."""
from time import perf_counter

import numpy as np
import torch
import triton
import triton.language as tl

from recsa_round import Reader
from recsa_stream import _one,core,sizes
from recsa_step import fingerprint


@triton.jit
def _advance(Q,K,V,Rot,Y,Pos,T:tl.constexpr,N:tl.constexpr,LEVELS:tl.constexpr):
    _one(Q,K,V,Rot,Y,None,tl.load(Pos).to(tl.int32),T,N,64,LEVELS,False)


def depth(end,levels):
    """Number of writes including the new leaf at position end-1."""
    assert end>0
    count = 1
    while count<levels and end%8==0:
        count += 1
        end //= 8
    return count


def draws(seed,steps):
    random = np.random.default_rng(seed)
    return random.gumbel(size=(steps,10000)).astype('f4')*np.float32(.85)


def prefixes(a,b):
    mismatch, = np.where(a!=b)
    return int(mismatch[0]) if len(mismatch) else len(a)


def counts(n,k):
    sizes_ = sizes(n)
    return [k//8**i for i in range(len(sizes_))]


def digest(cache,start,stop):
    # Bulk transfer avoids synchronizing once per small slice on a busy GPU.
    pieces = [t[:,:,j:k].contiguous().view(torch.uint8).flatten()
              for m in cache.memory for part in (m.ks,m.vs)
              for t,j,k in zip(part,counts(cache.capacity,start),
                              counts(cache.capacity,stop),strict=True)]
    return fingerprint([torch.cat(pieces)])


def choose(z,g):
    return (z.float().view(1,-1)+g).argmax(1)


@torch.no_grad()
def eager(reader,x,noise,compact):
    n,steps = x.size(1),len(noise)
    cache = Reader(*reader,n,compact,False,0.)
    cache.prefill(x[:,:-steps])
    prev = x[:,-steps:-steps+1]
    logits,ids = [],[]
    for g in noise:
        h = cache.append(prev)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z = reader[0].read(h)
        prev = choose(z,g).view(1,1)
        logits.append(z.flatten())
        ids.append(prev)
    assert cache.summary()['writes']==counts(n,n)
    return (torch.stack(logits),torch.cat(ids,1).flatten(),
            digest(cache,n-steps,n),digest(cache,0,n-steps))


class Generator:
    """The position and token to append are tensors. Only carry depth is static."""
    def __init__(self,reader,n,steps,record=True):
        self.cache = Reader(*reader,n,True,False,0.)
        self.model = reader[0]
        self.n = n
        self.levels = len(sizes(n))
        self.start = n-steps
        self.steps = steps
        self.schedule = [depth(i+1,self.levels) for i in range(self.start,n)]
        self.eight = torch.arange(8,device='cuda')
        self.token = torch.zeros((1,1),device='cuda',dtype=torch.long)
        self.seed = torch.zeros_like(self.token)
        self.i = torch.zeros(1,dtype=torch.long,device='cuda')
        self.noise = torch.empty((steps,10000),device='cuda')
        self.ids = torch.empty(steps,dtype=torch.long,device='cuda')
        self.logits = torch.empty_like(self.noise,dtype=torch.bfloat16) if record else None
        self.graphs = {}
        self.capture = {}

    def rewind(self):
        self.i.zero_()
        self.token.copy_(self.seed)

    @torch.no_grad()
    def prepare(self,x,g):
        assert x.shape==(1,self.n) and g.shape==self.noise.shape
        for mem in self.cache.memory:
            mem.count = 0
            mem.writes = counts(self.n,0)
        self.cache.prefill(x[:,:self.start])
        self.seed.copy_(x[:,self.start:self.start+1])
        self.noise.copy_(g)
        self.rewind()

    @torch.no_grad()
    @torch.autocast('cuda',dtype=torch.bfloat16)
    def step(self,writes):
        cache = self.cache
        pos = self.i+self.start
        slots = [pos>>(3*d) for d in range(writes)]
        indices = [slot*8+self.eight for slot in slots[1:]]
        x = self.model.table(self.token)
        for layer,mem,pool in zip(self.model.layers,cache.memory,cache.pools,strict=True):
            q,k,v = core.qkv(layer,x)
            mem.ks[0].index_copy_(2,pos,k.bfloat16())
            mem.vs[0].index_copy_(2,pos,v)
            for level in range(1,writes):
                children = indices[level-1]
                keys = mem.ks[level-1].index_select(2,children)
                values = mem.vs[level-1].index_select(2,children)
                with torch.autocast('cuda',enabled=False):
                    parent,_ = pool(keys.unsqueeze(2))
                mem.ks[level].index_copy_(2,slots[level],parent.bfloat16())
                mem.vs[level].index_copy_(2,slots[level],values.mean(2,keepdim=True))
            y = torch.empty_like(q,dtype=torch.bfloat16,memory_format=torch.contiguous_format)
            _advance[(4,)](q.contiguous(),mem.k,mem.v,cache.rot,y,pos,self.n,
                           mem.k.size(2),self.levels,num_warps=4)
            x = core.update(layer,x,y)
        z = self.model.read(self.model.norm(x)).view(1,-1)
        if self.logits is not None:
            self.logits.index_copy_(0,self.i,z)
        choice = choose(z,self.noise.index_select(0,self.i))
        self.token.copy_(choice.view(1,1))
        self.ids.index_copy_(0,self.i,choice)
        self.i.add_(1)

    @torch.no_grad()
    def compile(self):
        assert not self.graphs
        # Warm up on the actual stream so every cascade has valid children.
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for i,d in enumerate(self.schedule):
                if d not in self.graphs:
                    self.graphs[d] = graph = torch.cuda.CUDAGraph()
                    prior = self.token.clone()
                    self.step(d)
                    self.i.fill_(i)
                    self.token.copy_(prior)
                    torch.cuda.synchronize()
                    t = perf_counter()
                    with torch.cuda.graph(graph,stream=s):
                        self.step(d)
                    torch.cuda.synchronize()
                    self.capture[d] = perf_counter()-t
                self.graphs[d].replay()
        torch.cuda.current_stream().wait_stream(s)
        self.rewind()

    @torch.no_grad()
    def generate(self):
        for d in self.schedule:
            self.graphs[d].replay()

    def poison(self,value):
        for m in self.cache.memory:
            for cells in (m.ks,m.vs):
                for i,t in enumerate(cells):
                    t[:,:,self.start//8**i:].fill_(value)

    def validate(self,z,ids,suffix,prefix):
        assert int(self.i)==self.steps and torch.equal(self.token.flatten(),ids[-1:])
        assert torch.equal(self.logits,z),torch.nonzero(self.logits!=z)[0]
        assert torch.equal(self.ids,ids) and torch.isfinite(z).all()
        assert digest(self.cache,0,self.start)==prefix
        assert digest(self.cache,self.start,self.n)==suffix
