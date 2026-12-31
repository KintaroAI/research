"""F464. Materialize only the requested key precision and record each stream path."""
import numpy as np
import torch

from recsa_stream import ReaderCache,Records,sizes,rotations
from recsa_stream_checks import visible,stable


class Cache(Records):
    def __init__(self,n,compact,track=True,fill=0.):
        self.capacity = n
        self.size = sizes(n)
        self.count = 0
        self.writes = [0]*len(self.size)
        shape = (1,4,sum(self.size),64)
        self.k = torch.full(shape,fill,device='cuda',dtype=torch.bfloat16 if compact else torch.float)
        self.v = torch.full(shape,fill,device='cuda',dtype=torch.bfloat16)
        self.ks = self.k.split(self.size,dim=2)
        self.vs = self.v.split(self.size,dim=2)
        self.track = track
        self.paths = []
        assert self.k.untyped_storage().nbytes()+self.v.untyped_storage().nbytes()==self.bytes()

    def walk(self,q,rot,trace=False):
        y,p = super().walk(q,rot,self.track or trace)
        if self.track:
            self.paths.append(p[0])
        return y,p


def pool32(pool):
    return lambda x:pool(x.float())


class Reader(ReaderCache):
    def __init__(self,model,pools,n,compact,track,fill):
        self.model = model
        self.pools = [pool32(pool) for pool in pools]
        self.tree = True
        self.capacity = n
        self.device = model.table.weight.device
        self.rot = rotations(64,self.device)
        self.memory = [Cache(n,compact,track,fill) for _ in pools]


@torch.no_grad()
def replay(reader,x,compact,steps=256,track=True,fill=0.):
    cache = Reader(*reader,x.size(1),compact,track,fill)
    cache.prefill(x[:,:-steps])
    old = visible(cache)
    logits = []
    for token in x[:,-steps:].split(1,dim=1):
        h = cache.append(token)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            logits.append(cache.model.read(h))
    stable(cache,old)
    path = torch.stack([torch.stack(m.paths) for m in cache.memory],1) if track else None
    return torch.cat(logits,dim=1).float(),path,cache.summary()


@torch.no_grad()
def examples(pool):
    torch.manual_seed(4641)
    q,k,v = torch.randn(3,1,4,1024,64,device='cuda')
    rot = rotations(64,'cuda')
    k,v = k.bfloat16(),v.bfloat16()
    # A six-leaf partial group plus two appends, then an entire 64 block.
    for flat in (False,True):
        if flat:
            k.zero_()
            # The trained pool can shift identical keys. Force equal logits.
            q.zero_()
        keys,vals = [k],[v]
        for level in [1,2]:
            y,_ = pool(keys[-1].unflatten(2,(-1,8)).float())
            keys.append(y.bfloat16())
            vals.append(vals[-1].unflatten(2,(-1,8)).mean(3))
        outputs = []
        for fill in [-4.,11.]:
            mem = Cache(1024,True,fill=fill)
            mem.load([x[:,:,:510//8**j] for j,x in enumerate(keys)],
                     [x[:,:,:510//8**j] for j,x in enumerate(vals)])
            for i in range(510,576):
                mem.append(k[:,:,i:i+1],v[:,:,i:i+1],pool32(pool))
                if i in (510,511,512,575):
                    result,parents = mem.walk(q[:,:,i:i+1],rot)
                    outputs.extend([result,parents])
                    if flat and i==575:
                        # Full ties give the first seven plus the current group.
                        assert parents[0,0,0].tolist()==[0,1,2,3,4,5,6,8]
                        assert parents[0,0,1].tolist()==[0,1,2,3,4,5,6,71]
            for j,end in enumerate(mem.writes):
                assert end==576//(8**j)
                assert torch.equal(mem.ks[j][:,:,:end],keys[j][:,:,:end])
                assert torch.equal(mem.vs[j][:,:,:end],vals[j][:,:,:end])
        assert all(torch.equal(a,b) for a,b in zip(outputs[:8],outputs[8:]))


def measures(record,storage,dense):
    diff = (record['paths'][:,0]!=record['paths'][:,1]).any(-1)
    # window, token, layer, head, internal depth
    changes = diff.any((2,3,4))
    delta = record['loss'][:,1,0]-record['loss'][:,0,0]
    assert changes.shape==delta.shape==(8,256)
    kl = record['kl'][:,0]
    agrees = record['yes'][:,0]
    def risk(flag):
        return dict(count=int(flag.sum()),kl=float(kl[flag].mean()) if flag.any() else None,
                    wrong=int((~agrees[flag]).sum()))
    return dict(kl=float(kl.mean()),agreement=float(agrees.mean()),mean=float(delta.mean()),
        tail=float(np.quantile(abs(delta),.99)),peak=float(abs(delta).max()),
        high=int((abs(delta)>1).sum()),worst=float(kl.max()),ratio=storage['bytes']/dense,
        cache=storage,changed=risk(changes),same=risk(~changes),levels=diff.sum((0,1,2,3)).tolist(),
        path=int(diff.any(-1).sum()))
