"""F237. Extend F232 without changing its query kernel or live pages.

Each address is (layer, first block, exclusive end block). A leaf and
its ancestors can overlap in time but have distinct addresses. The
directory never deduplicates equal content. Use one archive per stream.
"""
import torch
from torch.nn.functional import scaled_dot_product_attention

from forest_cache import B, Pages


class RetainedPages(Pages):
    """Intercept retiring siblings between scheduling and overwriting them."""
    def __init__(self, cache, layer, host, directory, clocks):
        super().__init__(cache.prior)
        self.kv = cache.kv
        self.layer = layer
        self.host = host
        self.directory = directory
        self.clocks = clocks

    def append(self):
        end = self.end
        slot, action = super().append()
        if action is not None:
            left, width = action
            mid = end-width//2
            pair = (self.layer, end-width, mid), (self.layer, mid, end)
            k = len(self.directory)
            assert k+2 <= len(self.host) and all(a not in self.directory for a in pair)
            self.directory[pair[0]] = k
            self.directory[pair[1]] = k+1
            if self.clocks is not None:
                begin, finish = self.clocks[k//2]
                begin.record()
            # Copies and the following F232 merge are queued on one stream.
            # Both child buffers are still intact here.
            self.host[k].copy_(self.kv[left], non_blocking=True)
            self.host[k+1].copy_(self.kv[slot], non_blocking=True)
            if self.clocks is not None:
                finish.record()
        return slot, action


class Archive:
    """A preallocated host bank plus references to the current GPU roots.

    Call begin() immediately after Stream.reset() and seal() after the
    last block. Query methods fill caller-owned tensors on the current
    CUDA stream. Finish using the archive before resetting the stream.
    """
    def __init__(self, stream):
        self.layers = stream.layers
        self.blocks = stream.blocks
        self.device = self.layers[0].kv.device
        like = self.layers[0].kv
        self.shape = like.shape[1:]
        # Merges add one new node and consume two old nodes. After N
        # pages and M merges there are N-M active pages.
        merges = sum(self.blocks-len(layer.kv) for layer in self.layers)
        self.host = torch.empty(2*merges, *self.shape, device='cpu', dtype=like.dtype,
                                pin_memory=like.is_cuda)
        self.stored = {}
        self.live = {}
        self.sealed = False

    def begin(self, clocks=None):
        if any(layer.pages.block for layer in self.layers):
            raise RuntimeError('reset the stream before opening its archive')
        if clocks is not None and 2*len(clocks) != len(self.host):
            raise ValueError('one event pair per merge required')
        self.stored.clear()
        self.live.clear()
        self.sealed = False
        holders = []
        for i, layer in enumerate(self.layers):
            layer.pages = RetainedPages(layer,i,self.host,self.stored,clocks)
            holders.append(layer.pages)
        self.holders = tuple(holders)

    def seal(self):
        if self.sealed or not hasattr(self,'holders'):
            raise RuntimeError('no open archive')
        for layer, pages in zip(self.layers,self.holders,strict=True):
            if layer.pages is not pages or pages.block != self.blocks:
                raise RuntimeError('need a completed stream')
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        assert len(self.stored)==len(self.host)
        self.roots = []
        for i, layer in enumerate(self.layers):
            intervals = []
            for end, (slot,width) in layer.pages.live.items():
                key = (i,end-width,end)
                assert key not in self.stored
                self.live[key] = slot
                intervals.append(key)
            self.roots.append(sorted(intervals))
        self.sealed = True

    def _source(self, address):
        layer, _, _ = address
        if not self.sealed or self.layers[layer].pages is not self.holders[layer]:
            raise RuntimeError('reads require the sealed, unmodified stream')
        if address in self.stored:
            return self.host[self.stored[address]]
        return self.layers[layer].kv[self.live[address]]

    def fetch(self, address, out):
        """Fetch any generated node directly by its interval, including a leaf."""
        src = self._source(address)
        if out.shape != self.shape or out.device != self.device or out.dtype != self.host.dtype:
            raise ValueError('expected a page on the reader device')
        out.copy_(src,non_blocking=True)
        return out

    def interval(self, layer, start, end, out):
        """Exact [start,end) in byte positions. Fetch only intersected leaves."""
        if not 0<=start<end<=self.blocks*B or not 0<=layer<len(self.layers):
            raise ValueError((layer,start,end))
        if (out.shape!=(end-start,*self.shape[1:]) or out.device!=self.device
                or out.dtype!=self.host.dtype):
            raise ValueError('reserve one matching row per token on the reader device')
        for block in range(start//B, (end-1)//B+1):
            pos = block*B
            lo,hi = max(start,pos),min(end,pos+B)
            src = self._source((layer,block,block+1))
            out[lo-start:hi-start].copy_(src[lo-pos:hi-pos], non_blocking=True)
        return out

    def open_path(self, layer, block, out, limit=None):
        """Expand a live root toward one leaf, fetching both children per split.

        Return ordered addresses for the filled pages of out. limit counts
        allowed splits. The caller can replace each opened node by its two
        children, leaving all siblings available for a disjoint read.
        """
        if (not 0<=block<self.blocks or not 0<=layer<len(self.layers) or
                (limit is not None and (type(limit) is not int or limit<0))):
            raise ValueError((layer,block,limit))
        if not self.sealed or self.layers[layer].pages is not self.holders[layer]:
            raise RuntimeError('stale or incomplete archive')
        _,lo,hi = next(a for a in self.roots[layer] if a[1]<=block<a[2])
        depth = (hi-lo).bit_length()-1
        if limit is not None:
            depth = min(limit,depth)
        if len(out)<2*depth:
            raise ValueError('reserve both children for each split')
        path = []
        for _ in range(depth):
            mid = (lo+hi)//2
            for key in ((layer,lo,mid),(layer,mid,hi)):
                self.fetch(key,out[len(path)])
                path.append(key)
            if block<mid:
                hi = mid
            else:
                lo = mid
        return path


def full_read(query, history):
    """One query per head, all positions in the supplied exact history visible."""
    k,v = history.transpose(0,1).unsqueeze(0).unbind(-2)
    return scaled_dot_product_attention(query,k,v)[0,:,0]
