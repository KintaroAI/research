"""F247. Single-query page reductions and four-path reads from immutable children."""
import torch
import triton
import triton.language as tl

import forest_cache as cache

B = cache.B


@triton.jit
def _page(Z, KV, Bias, Part, Scores, SEARCH: tl.constexpr):
    """Compute one normalized partial sum per head and occupied page."""
    page = tl.program_id(0) // 4
    h = tl.program_id(0) % 4
    r = tl.arange(0, 128)
    d = tl.arange(0, 64)
    q = tl.load(Z+h*192+d)
    offset = ((page*128+r)*4+h)*128
    k = tl.load(KV+offset[:, None]+d[None, :])
    v = tl.load(KV+offset[:, None]+64+d[None, :])
    raw = tl.sum(k*q[None, :], 1)*0.125
    bias = tl.load(Bias+page*128+r)
    if SEARCH:
        tl.store(Scores+(page*4+h)*128+r, tl.where(bias>0., raw, -float("inf")))
    z = raw+bias
    peak = tl.max(z, 0)
    w = tl.exp(z-peak)
    total = tl.sum(w, 0)
    value = tl.sum(v*w[:, None], 0)/total
    dest = Part+(page*4+h)*65
    tl.store(dest+d, value)
    tl.store(dest+64, peak+tl.log(total))


@triton.jit
def _collect(Part, Out, Lse, N, PAD: tl.constexpr):
    h = tl.program_id(0)
    j = tl.arange(0, PAD)
    d = tl.arange(0, 64)
    loc = Part+(j*4+h)*65
    z = tl.load(loc+64, mask=j<N, other=-float('inf'))
    value = tl.load(loc[:, None]+d[None, :], mask=j[:, None]<N, other=0.)
    peak = tl.max(z, 0)
    w = tl.exp(z-peak)
    total = tl.sum(w, 0)
    tl.store(Out+h*64+d, tl.sum(w[:, None]*value, 0)/total)
    tl.store(Lse+h, peak+tl.log(total))


@triton.jit
def _open(Z, KV, Scores, Heap, Codes, Out, Lse, N,
          PAD: tl.constexpr, T: tl.constexpr, DEPTH: tl.constexpr):
    h = tl.program_id(0)
    i = tl.arange(0, PAD)
    r = tl.arange(0, 4)
    d = tl.arange(0, 64)
    offset = (i//128*4+h)*128+i%128
    z = tl.load(Scores+offset, mask=i<N*128, other=-float('inf'))
    if tl.max(z, 0) == -float('inf'):
        return
    selected = tl.full((4,), 0, tl.int32)
    chosen = tl.full((4,), 0., tl.float32)
    for j in tl.static_range(4):
        top, ix = tl.max(z, 0, return_indices=True)
        selected = tl.where(r==j, ix, selected)
        chosen = tl.where(r==j, top, chosen)
        z = tl.where(i==ix, -float('inf'), z)
    # A key in page p has address 128*p + offset. Both children
    # are immediately addressable even across a page boundary.
    addr = tl.load(Codes+selected//128)*128+selected%128
    width = tl.full((4,), 1, tl.int32)
    for j in tl.static_range(DEPTH):
        width = tl.where(addr*width<T, width*2, width)
    norm = tl.load(Lse+h)
    base = tl.load(KV+((selected[:, None]*4+h)*128+64+d[None, :]))
    weight = tl.exp(chosen-norm)*width
    change = -weight[:, None]*base
    delta = -weight
    q = tl.load(Z+h*192+d)
    for _ in tl.static_range(DEPTH):
        live = addr<T
        a = tl.where(live, 2*addr, addr)
        b = tl.where(live, a+1, a)
        left = tl.load(Heap+(a[:, None]*4+h)*128+d[None, :], mask=live[:, None], other=0.)
        right = tl.load(Heap+(b[:, None]*4+h)*128+d[None, :], mask=live[:, None], other=0.)
        lo = tl.sum(q[None, :]*left, 1)*.125
        hi = tl.sum(q[None, :]*right, 1)*.125
        keep = tl.where(hi>lo, a, b)
        sibling = tl.load(Heap+(keep[:, None]*4+h)*128+64+d[None, :],
                          mask=live[:, None], other=0.)
        width = tl.where(live, width>>1, width)
        w = tl.where(live, tl.exp(tl.minimum(lo, hi)-norm)*width, 0.)
        change += w[:, None]*sibling
        delta += w
        chosen = tl.where(live, tl.maximum(lo, hi), chosen)
        addr = tl.where(hi>lo, b, a)
    leaf = tl.load(Heap+(addr[:, None]*4+h)*128+64+d[None, :])
    last = tl.exp(chosen-norm)
    change += last[:, None]*leaf
    delta += last
    old = tl.load(Out+h*64+d)
    tl.store(Out+h*64+d, (old+tl.sum(change, 0))/(1.+tl.sum(delta, 0)))


class Reader(cache.Store):
    """Use identical page reads for all arms. Archive only the final Key4 layer."""
    def __init__(self, prior, blocks, like, search=False):
        assert blocks>=8 and not blocks & (blocks-1)
        self.blocks = blocks
        self.search = search
        if search:
            assert prior==4
            self.archive = like.new_empty(2*blocks, B, 4, 2, 64)
            self.codes = torch.zeros(cache.occupied(blocks-1, prior),
                                     dtype=torch.int32, device=like.device)
        super().__init__(prior, blocks, like)

    def reset(self):
        super().reset()
        self.retired = set()
        if self.search:
            self.codes.zero_()
            # Cannot be read before initialization. Poison unused slots.
            self.archive.fill_(torch.nan)

    def begin(self, weighted):
        if self.search:
            assert weighted
            n = max(0, self.pages.block-self.prior)
            if n & (n-1):
                end = self.pages.end
                width = 1 << self.pages.level
                code = (self.blocks+end)//width-1
                lhs = self.pages.live[end-width//2][0]
                rhs = self.pages.live[end][0]
                for child, slot in ((2*code, lhs), (2*code+1, rhs)):
                    assert child not in self.retired
                    self.archive[child].copy_(self.kv[slot])
                    self.retired.add(child)
                self.codes[lhs].fill_(code)
        return super().begin(weighted)

    def read(self, z, pages):
        assert z.shape==(1, 4, 3, 64) and z.is_contiguous() and z.dtype==torch.float32
        part = z.new_empty(pages, 4, 65)
        y = z.new_empty(1, 256)
        lse = z.new_empty(4)
        ranks = z.new_empty(pages, 4, 128) if self.search else None
        _page[(pages*4,)](z, self.kv, self.bias, part, ranks, self.search)
        size = triton.next_power_of_2(pages)
        _collect[(4,)](part, y, lse, pages, size)
        if self.search and pages>=7:
            _open[(4,)](z, self.kv, ranks, self.archive, self.codes, y, lse,
                        pages, size*128, self.blocks*B, self.blocks.bit_length()-1)
        return y

    def attend(self, z, pages):
        z = z.contiguous()
        self.kv.flatten(0, 1).index_copy_(0, self.index, z[:, :, 1:])
        self.bias.flatten().index_fill_(0, self.index, 0.)
        self.index.add_(1)
        return self.read(z, pages)


class Stream(cache.Stream):
    def __init__(self, model, arm, length):
        assert arm in ('Dense','Recent','Key4')
        super().__init__(model, 'Recent' if arm=='Key4' else arm, length)
        self.layers = [Reader(c.prior, self.blocks, model.embed.weight,
                              arm=='Key4' and i==3) for i, c in enumerate(self.layers)]

    def counters(self):
        record = super().counters()
        last = self.layers[-1]
        record.update(archive=last.archive.nbytes if last.search else 0,
                      codes=last.codes.nbytes if last.search else 0, stored=len(last.retired))
        return record
