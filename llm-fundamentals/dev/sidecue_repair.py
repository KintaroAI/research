"""F387. Correct a recovered eight-ID leaf after opening a single F381 path."""
from hashlib import sha256

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend

import bitdepth_wire as wire
import traverse_path as path
from subword_bitdepth import encode
from subword_common import cosine


ITEMS = path.TRAIN*8
BATCH = 256
STEPS = ITEMS*4//BATCH
CHECKS = (0,500,2000,4000,8000,STEPS)


def schedule():
    rng = np.random.default_rng(3872)
    batches = np.stack([rng.permutation(ITEMS) for _ in range(4)]).reshape(STEPS,BATCH)
    return batches,cosine(STEPS,500,.0005)


def views(parent,leaves,cues):
    """Return one recovered parent, two recovered leaves, and one supplied quote."""
    n = len(parent)
    return torch.cat([parent.reshape(n,1,512),leaves.reshape(n,2,512),cues.reshape(n,1,512)],1).half()


@torch.no_grad()
def addressed(tree,packet,cue):
    """For the oracle all eight passages are requested separately by known address."""
    h = wire.unpack(packet,3,'cuda')
    for d in (4,3,2):
        h = path.compose(tree,h,d)
    return views(h,path.compose(tree,h,1),path.queries(tree,cue))


@torch.no_grad()
def descend(tree,router,packet,cue):
    """No true address, answer, other children or neighboring source text in this call."""
    assert cue.shape==(len(packet),8,8)
    given = path.queries(tree,cue)
    q = path.fixed_keys(router,given,3)
    h = wire.unpack(packet,3,'cuda').repeat_interleave(8,0)
    rows = torch.arange(len(h),device=h.device)
    loc = torch.zeros_like(rows)
    for d in range(3):
        branch = path.logits(router,h,d,q[:,d]).squeeze(1).argmax(1)
        loc = loc*2+branch
        children = path.compose(tree,h,4-d).reshape(len(h),2,2,256)
        h = children[rows,branch]
    return loc.reshape(-1,8),views(h,path.compose(tree,h,1),given)


def donor(x,root):
    """Rotate one side of the known-address read, preserving the passage index."""
    assert len(x)%16==0 and x.shape[1:]==(4,512)
    return torch.cat((x[:,:3].roll(len(x)//2 if root else 0,0),x[:,3:].roll(0 if root else len(x)//2,0)),1)


def channels(x,label):
    assert label in ('Side','Self') and x.shape[1:]==(4,512)
    if label=='Side':
        return x
    return torch.cat((x[:,:3],x[:,1:2]),1)


def signatures(x):
    """Audit fingerprints of the four actual inputs in each read. Never a model input."""
    assert x.shape[1:]==(4,512)
    parts = x.half().contiguous().cpu().numpy().reshape(-1,512)
    raw = b''.join(sha256(value).digest() for value in parts)
    return np.frombuffer(raw,dtype='u1').reshape(-1,8,4,32)


def stats(x):
    """Population statistics on each of the four training fields."""
    center,scale = [],[]
    for i in range(4):
        variance,mean = torch.var_mean(x[:,i].float(),dim=0,correction=0)
        center.append(mean)
        scale.append(variance.clamp_min(1e-12).rsqrt())
    return torch.stack(center),torch.stack(scale)


class Repair(nn.Module):
    def __init__(self,label,moments):
        super().__init__()
        self.label = label
        for name,values in zip(('center','scale'),moments,strict=True):
            self.register_buffer(name,channels(values.unsqueeze(0),label).squeeze(0).clone())
        self.first = nn.Linear(2048,2048)
        self.last = nn.Linear(2048,512)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self,features):
        actual = channels(features,self.label).float()
        z = ((actual-self.center)*self.scale).flatten(1)
        change = self.last(F.gelu(self.first(z)))
        restored = actual[:,2]+change.float()/16
        return restored.half().float().view(-1,2,256)


def fresh(label,moments):
    torch.manual_seed(3871)
    return Repair(label,moments).cuda()


def source(batch):
    """Keep ID labels in float32 when making a single tensor for the captured step."""
    assert batch.shape[1]==5*512+8 and batch.dtype==torch.float32
    features = batch[:,:4*512].reshape(-1,4,512)
    truth = batch[:,4*512:5*512].reshape(-1,2,256).detach()
    ids = batch[:,5*512:].long()
    return features,truth,ids


def objective(tree):
    def compute(net,batch):
        features,truth,ids = source(batch)
        h = net(features)
        logits = tree.read(h).float()
        text = F.cross_entropy(logits.flatten(0,1),ids.flatten())
        latent = (1-F.cosine_similarity(h,truth,dim=-1)).mean()
        acc = (logits.argmax(-1)==ids).float().mean()
        return text+.5*latent,text,latent,acc
    return compute


def combine(x,ids):
    assert x.shape[1:]==(5,512) and ids.shape==(len(x),8)
    return torch.cat((x.flatten(1).float(),ids.float()),1)


@torch.no_grad()
def answer(tree,net,words):
    assert words.shape[1:]==(4,512) and len(words)%BATCH==0
    result = []
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for x in words.split(BATCH):
            h = x[:,2].float().contiguous().view(-1,2,256) if net is None else net(x.float())
            result.append(tree.read(h).argmax(-1))
    return torch.cat(result).reshape(-1,8,8).cpu().numpy().astype('<u2')


@torch.no_grad()
def prepare(tree,ids):
    """Supervision includes the true hidden answer. Reader inputs end at field four."""
    first,second = np.split(ids.reshape(-1,8,16),2,axis=2)
    packet = wire.pack(encode(tree,ids),3)
    inputs = addressed(tree,packet,first)
    teacher = path.queries(tree,second).reshape(-1,1,512).half()
    return torch.cat([inputs,teacher],1)


def stop(history,step):
    baseline = history['0']['acc']
    return step==4000 and max(history[p]['acc'] for p in ('2000','4000'))<baseline-.05
