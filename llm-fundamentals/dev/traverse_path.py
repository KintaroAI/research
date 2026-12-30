"""Query-conditioned descent from a single stored 128-ID root in F381."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend

import bitdepth_wire as wire
import subword_bitdepth as deep

TRAIN = 131072
BATCH = 64
STEPS = TRAIN*8//BATCH
KEY = 128
LEVELS = ((0,1),(1,3),(3,7))
MODES = {'Three':3,'Shuffled':3,'Control':16}


def literal(ids):
    """Each of 8 cells stores 6 radix-10,000 prefix IDs in 80 bits and 8 answers in 112 bits."""
    assert ids.shape==(len(ids),128) and ids.min()>=0 and ids.max()<10000
    records = bytearray()
    for row in ids.reshape(-1,16):
        key = 0
        for v in row[:6]:
            key = key*10000+int(v)
        records.extend(key.to_bytes(10,'big'))
        records.extend(sum(int(v)<<(j*14) for j,v in enumerate(row[8:])).to_bytes(14,'little'))
    return np.frombuffer(records,dtype='u1').reshape(-1,192)


def unpack(blob):
    assert blob.shape==(len(blob),192) and blob.dtype==np.uint8
    data = blob.reshape(-1,24)
    keys = np.empty((len(data),6),dtype='<u2')
    for i,row in enumerate(data):
        value = int.from_bytes(row[:10],'big')
        for j in reversed(range(6)):
            value,keys[i,j] = divmod(value,10000)
        assert value==0
    bits = np.unpackbits(data[:,10:],axis=-1,bitorder='little')
    values = bits.reshape(-1,8,14) @ (1<<np.arange(14))
    assert values.max()<10000
    return keys.reshape(-1,8,6),values.astype('<u2').reshape(-1,8,8)


def prefix(queries,keys):
    """First best positional match. Exact lookup wins whenever the prefix is intact."""
    return (queries[:,:,None,:keys.shape[-1]]==keys[:,None]).sum(-1).argmax(-1)


def unique(queries):
    same = (queries[:,:,None]==queries[:,None]).all(-1)
    return same.sum(-1)==1


def wrong(q):
    n = len(q)
    i = np.arange(n)[:,None]
    return q[(i+n//2)%n,(np.arange(8)+i)%8]


def schedules(length):
    starts = np.random.default_rng(3811).integers(length-127,size=TRAIN)
    draw = np.random.default_rng(3812)
    batches = np.stack([draw.permutation(TRAIN) for _ in range(8)]).reshape(STEPS,BATCH)
    swap = np.random.default_rng(3813).random((STEPS,BATCH,8)).argsort(-1)
    return starts,batches,swap


def standardize(features):
    """Compute statistics once from the training archive, separately at each depth."""
    center,scale = [],[]
    for lo,hi in (*LEVELS,(7,15)):
        var,mean = torch.var_mean(features[:,lo:hi].float(),dim=(0,1),correction=0)
        center.append(mean)
        scale.append(var.clamp_min(1e-12).rsqrt())
    return torch.stack(center),torch.stack(scale)


def mlp(count):
    return nn.Sequential(nn.Linear(512,1024),nn.GELU(),nn.Linear(1024,count*KEY))


class Router(nn.Module):
    """The output keys face either all eight cues at once in training or one isolated query."""
    def __init__(self,stats):
        super().__init__()
        self.register_buffer('center',stats[0])
        self.register_buffer('scale',stats[1])
        self.query = mlp(3)
        self.maps = nn.ModuleList([mlp(2) for _ in LEVELS])

    def keys(self,x,d):
        flat = x.reshape(-1,512).float()
        h = (flat-self.center[d])*self.scale[d]
        pred = (self.query if d==3 else self.maps[d])(h)
        return F.normalize(pred.float().reshape(len(flat),-1,KEY),dim=-1)

    def objective(self,values):
        n = len(values)
        query = self.keys(values[:,7:],3)
        loss,stats = [],[]
        for d,(lo,hi) in enumerate(LEVELS):
            a = query[:,d]
            b = self.keys(values[:,lo:hi],d).reshape(-1,KEY)
            logits = (a@b.T).float()*20
            truth = torch.arange(8*n,device=logits.device)//(4>>d)
            idx = (truth//2*2)[:,None]+torch.arange(2,device=logits.device)
            selected = logits.gather(1,idx)
            loss.append(.5*(F.cross_entropy(logits,truth)+F.cross_entropy(selected,truth%2)))
            stats.append((selected.argmax(1)==truth%2).float().mean())
        return torch.stack(loss).mean(),*stats


def update(model,batch):
    return model.objective(batch)


def compose(tree,values,d):
    """Expand parents in the same matrix shapes as F357."""
    n = 16<<(4-d)
    assert len(values)%n==0
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        return torch.cat([tree.expand(v,d) for v in values.split(n)])


def queries(tree,ids):
    seq = torch.as_tensor(np.ascontiguousarray(ids),device='cuda',dtype=torch.long).reshape(-1,8)
    assert len(seq)%256==0
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        return torch.cat([tree.encode(v) for v in seq.split(256)]).reshape(-1,8,512)


def atlas(tree,packet,question):
    """The first seven entries come exclusively from the saved root. Remaining eight are cues."""
    root = wire.unpack(packet,tree.bits,'cuda')
    middle = compose(tree,root,4)
    bottom = compose(tree,middle,3)
    n = len(root)
    return torch.cat([root.reshape(n,1,512),middle.reshape(n,2,512),
                      bottom.reshape(n,4,512),queries(tree,question)],dim=1).half()


@torch.no_grad()
def features(tree,ids):
    packet = wire.pack(deep.encode(tree,ids),tree.bits)
    return atlas(tree,packet,ids.reshape(-1,8,16)[:,:,:8])


def fixed_keys(net,x,d):
    """Match reduction order during full auditing and sparse reading."""
    flat = x.reshape(-1,512)
    assert len(flat)%256==0
    return torch.cat([net.keys(chunk,d) for chunk in flat.split(256)])


def logits(net,parent,d,q):
    keys = fixed_keys(net,parent,d).view(len(q),-1,2,KEY)
    return ((keys*q[:,None,None,:]).sum(-1)*20).float()


@torch.no_grad()
def exhaustive(net,values):
    n = len(values)
    q = fixed_keys(net,values[:,7:],3).reshape(n,8,3,KEY)
    score = []
    for d,(lo,hi) in enumerate(LEVELS):
        k = fixed_keys(net,values[:,lo:hi],d).reshape(n,hi-lo,2,KEY)
        z = (k[:,None]*q[:,:,d,None,None,:]).sum(-1)*20
        score.append(z)
    return torch.cat(score,2)


def choose(location,prior,local,width):
    """Ties go to the earliest address. Return selected paths in address order."""
    candidates = prior[:,:,None]+local.double().log_softmax(-1)
    scores = candidates.flatten(1)
    order = scores.argsort(dim=1,descending=True,stable=True)[:,:width].sort(1).values
    address = location.gather(1,order//2)*2+order%2
    return address,scores.gather(1,order),order


def start(n,device):
    return torch.zeros(n,1,device=device,dtype=torch.long),torch.zeros(n,1,device=device,dtype=torch.double)


def replay(scores,width):
    flat = scores.reshape(-1,7,2)
    addr,cost = start(len(flat),scores.device)
    rows = torch.arange(len(flat),device=scores.device)
    for d,(lo,_) in enumerate(LEVELS):
        local = flat[rows[:,None],lo+addr]
        addr,cost,_ = choose(addr,cost,local,1 if d==2 else width)
    return addr.reshape(-1,8)


@torch.no_grad()
def live(tree,net,packet,cue,width):
    """No text, descendants, true child addresses or full score tables are available here."""
    assert width in (1,2)
    n = len(packet)
    assert cue.shape==(n,8,8)
    q = fixed_keys(net,queries(tree,cue),3)
    # Each query is independent, including different queries about the same root.
    x = wire.unpack(packet,tree.bits,'cuda').repeat_interleave(8,0).unsqueeze(1)
    addr,cost = start(len(x),x.device)
    rows = torch.arange(len(x),device=x.device)
    logs = []
    for d in range(3):
        local = logits(net,x,d,q[:,d])
        logs.append(local)
        addr,cost,take = choose(addr,cost,local,1 if d==2 else width)
        if d==2:
            # The final choice is already known, so only one 32-ID parent is needed.
            x = x[rows[:,None],take//2]
            take = take%2
        children = compose(tree,x.flatten(0,1),4-d).reshape(len(rows),-1,2,256)
        x = children[rows[:,None],take]
    leaves = compose(tree,x.squeeze(1),1).reshape(len(rows),2,2,256)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        answer = torch.cat([tree.read(y).argmax(-1) for y in leaves[:,1].contiguous().split(256)])
    return addr.reshape(n,8),answer.reshape(n,8,8),torch.cat(logs,1).view(n,8,-1,2)
