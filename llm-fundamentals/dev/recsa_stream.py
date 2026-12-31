"""F456. Preallocated chronological KV cache, one-time carries and a one-token read.

_one specializes F423's _walk for one visible position and a fixed capacity.
It keeps the same arithmetic and tie order so route drift is measurable.
"""
import torch
import triton
import triton.language as tl

from torch.nn import functional as F
from torch.nn.attention import SDPBackend,sdpa_kernel
import recsa_core as core
import recsa_walk as full
from walk_checks import rotations


@triton.jit(do_not_specialize=["pos"])
def _one(Q,K,V,Rot,Out,Trace,pos,T:tl.constexpr,N:tl.constexpr,R:tl.constexpr,
          LEVELS:tl.constexpr,REPORT:tl.constexpr):
    query = tl.program_id(0)
    head = query
    d = tl.arange(0,32)
    slots = tl.arange(0,64)
    left = tl.load(Q + query*64 + d).to(tl.float32)
    right = tl.load(Q + query*64 + 32 + d).to(tl.float32)
    num0 = tl.full((32,),0.,tl.float32)
    num1 = tl.full((32,),0.,tl.float32)
    peak = -1.e30
    denom = 0.
    ids = slots
    for level in tl.static_range(LEVELS-1,-1,-1):
        block = 1 << (3*level)
        start = 0
        for parent in tl.static_range(level):
            start += (T + (1 << (3*parent))-1)//((1 << (3*parent)))
        now = pos // block
        valid = ids <= now
        count = tl.sum(valid.to(tl.int32),0)
        dist = tl.maximum(count-1-slots,0)
        cc = tl.load(Rot + dist[:,None]*32 + d[None,:])
        ss = tl.load(Rot + (R+dist[:,None])*32 + d[None,:])
        index = (head*N + start + tl.where(valid,ids,0))[:,None]*64 + d[None,:]
        a = tl.load(K+index)
        b = tl.load(K+index+32)
        dot = (left[None,:]*cc-right[None,:]*ss)*a + (left[None,:]*ss+right[None,:]*cc)*b
        logits = tl.sum(dot,1)*.125
        if level > 0:
            rank = tl.where(valid,tl.where(ids==now,1.e30,logits),-float('inf'))
            cutoff = tl.min(tl.topk(rank,8),0)
            strong = rank > cutoff
            tied = rank == cutoff
            need = 8-tl.sum(strong.to(tl.int32),0)
            selected = valid & (strong | (tied & (tl.cumsum(tied.to(tl.int32),0)<=need)))
            keep = valid & (~selected)
            parents = tl.sort(tl.where(selected,ids,T))
            if REPORT:
                address = ((query*(LEVELS-1)+LEVELS-1-level)*8)+slots
                tl.store(Trace+address,parents,slots<8)
            ids = tl.gather(parents,slots//8,axis=0)*8+(slots%8)
        else:
            keep = valid
        best = tl.maximum(peak,tl.max(tl.where(keep,logits,-1.e30),0))
        old = tl.exp(peak-best)
        w = tl.exp(tl.where(keep,logits-best,-float('inf')))
        denom = denom*old + tl.sum(w,0)
        num0 = num0*old + tl.sum(w[:,None]*tl.load(V+index).to(tl.float32),0)
        num1 = num1*old + tl.sum(w[:,None]*tl.load(V+index+32).to(tl.float32),0)
        peak = best
    tl.store(Out+query*64+d,num0/denom)
    tl.store(Out+query*64+32+d,num1/denom)


def sizes(n,tree=True):
    result = [n]
    while tree and n>64:
        n = (n+7)//8
        result.append(n)
    return result


class Records:
    """Cache writes are contiguous within each level. The incomplete tail stays unused."""
    def __init__(self,b,h,capacity,device,tree=True,fill=0.):
        self.size = sizes(capacity,tree)
        self.capacity = capacity
        self.count = 0
        shape = (b,h,sum(self.size),64)
        self.k = torch.full(shape,fill,device=device,dtype=torch.float32 if tree else torch.bfloat16)
        self.v = torch.full(shape,fill,device=device,dtype=torch.bfloat16)
        self.ks = self.k.split(self.size,dim=2)
        self.vs = self.v.split(self.size,dim=2)
        self.writes = [0]*len(self.size)

    def bytes(self):
        return sum(v.numel()*v.element_size() for v in (self.k,self.v))

    def put(self,level,slot,k,v):
        assert self.writes[level]==slot
        n = k.size(2)
        self.ks[level][:,:,slot:slot+n].copy_(k)
        self.vs[level][:,:,slot:slot+n].copy_(v)
        self.writes[level] += n

    def load(self,keys,values):
        assert self.count==0
        self.count = keys[0].size(2)
        assert self.count<=self.capacity
        for i in range(len(self.size)):
            n = self.count//8**i
            if not n:
                break
            if i<len(keys):
                self.put(i,0,keys[i][:,:,:n],values[i][:,:,:n])
            else:
                # A prefill may have lower depth than the reserved tree.
                # The caller must complete these extra closed nodes.
                break

    def extend_levels(self,pool):
        for level in range(1,len(self.size)):
            n = self.count//8**level
            if n and not self.writes[level]:
                k = self.ks[level-1][:,:,:8*n].unflatten(-2,(n,8))
                v = self.vs[level-1][:,:,:8*n].unflatten(-2,(n,8))
                with torch.autocast('cuda',enabled=False):
                    key,_ = pool(k)
                self.put(level,0,key,v.mean(-2))

    def append(self,k,v,pool):
        assert self.count<self.capacity and k.size(2)==v.size(2)==1
        n = self.count+1
        self.put(0,self.count,k,v)
        self.count = n
        for level in range(1,len(self.size)):
            if n%8:
                break
            children = self.ks[level-1][:,:,n-8:n].unsqueeze(2)
            values = self.vs[level-1][:,:,n-8:n].unsqueeze(2)
            with torch.autocast('cuda',enabled=False):
                key,_ = pool(children)
            n //= 8
            self.put(level,n-1,key,values.mean(-2))

    def walk(self,q,rot,trace=False):
        b,h = q.shape[:2]
        depth = len(self.size)
        y = torch.empty_like(q,dtype=self.v.dtype,memory_format=torch.contiguous_format)
        paths = torch.empty((b,h,depth-1,8),device=q.device,dtype=torch.int32) if trace else None
        _one[(b*h,)](q.contiguous(),self.k,self.v,rot,y,paths,self.count-1,self.capacity,
                     self.k.size(2),rot.size(1),depth,trace,num_warps=4)
        return y,paths


def rotated(q,k,v,rot):
    return core.rotate(q,*rot).to(v.dtype),core.rotate(k,*rot).to(v.dtype)


class ReaderCache:
    def __init__(self,model,pools,capacity,batch=1,fill=0.):
        self.model = model
        self.tree = pools is not None
        self.pools = pools if self.tree else [None]*len(model.layers)
        self.capacity = capacity
        self.device = model.table.weight.device
        self.rot = rotations(64 if self.tree else capacity,self.device)
        self.memory = [Records(batch,4,capacity,self.device,self.tree,fill) for _ in model.layers]

    @property
    def count(self):
        return self.memory[0].count

    @torch.no_grad()
    def prefill(self,ids):
        n = ids.size(1)
        assert 0<n<=self.capacity and self.count==0
        x = self.model.table(ids)
        with torch.autocast('cuda',dtype=torch.bfloat16),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            for layer,cache,pool in zip(self.model.layers,self.memory,self.pools,strict=True):
                q,k,v = core.qkv(layer,x)
                if self.tree:
                    keys,values,_ = core.build(k,v,pool,8,8)
                    y = full.walk(q,keys,values,self.rot)[0]
                    cache.load(keys,values)
                    cache.extend_levels(pool)
                else:
                    q,k = rotated(q,k,v,self.rot[:,:n])
                    cache.load([k],[v])
                    y = F.scaled_dot_product_attention(q,k,v,is_causal=True)
                x = core.update(layer,x,y)
            return self.model.norm(x)

    @torch.no_grad()
    def append(self,ids):
        pos = self.count
        assert ids.size(1)==1 and pos<self.capacity
        x = self.model.table(ids)
        with torch.autocast('cuda',dtype=torch.bfloat16),sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            for layer,cache,pool in zip(self.model.layers,self.memory,self.pools,strict=True):
                q,k,v = core.qkv(layer,x)
                if not self.tree:
                    q,k = rotated(q,k,v,self.rot[:,pos:pos+1])
                cache.append(k,v,pool)
                if self.tree:
                    y = cache.walk(q,self.rot)[0]
                else:
                    # Only the existing prefix and the current key are visible.
                    y = F.scaled_dot_product_attention(q,cache.k[:,:,:pos+1],cache.v[:,:,:pos+1])
                x = core.update(layer,x,y)
            return self.model.norm(x)

    def summary(self):
        writes = self.memory[0].writes.copy()
        assert all(m.writes==writes for m in self.memory)
        assert writes==[self.count//(8**j) for j in range(len(writes))]
        return dict(bytes=sum(c.bytes() for c in self.memory),levels=len(writes),
                    capacity=self.memory[0].size,writes=writes)
