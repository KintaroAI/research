"""F440. The writer sees 15 IDs. A listener sees one rounded vector and one literal."""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

import listener_adapter as bridge
from subword_common import Step

WRITERS = ('Joint','Predict')
READERS = ('MeanB','MeanA','Recent',*WRITERS)
BATCH = 256


def rms(table):
    return table.float().square().mean().sqrt().item()


def reference(lm,x):
    assert len(x)==4096
    return rms(lm.table(x[:,:15]).mean(1))


class Writer(nn.Module):
    def __init__(self,lm,length):
        super().__init__()
        self.layers = copy.deepcopy(lm.layers[:2]).requires_grad_(True)
        self.position = nn.Linear(15*256,256,bias=False)
        self.context = nn.Linear(256,256,bias=False)
        self.scale = length
        nn.init.normal_(self.position.weight,std=.002)
        nn.init.normal_(self.context.weight,std=.001)

    def forward(self,inputs,rotation):
        assert inputs.shape[1:]==(15,256)
        states = inputs
        for layer in self.layers:
            states = layer(states,rotation[:,:15])
        signal = self.context(F.layer_norm(states[:,-1].float(),(256,)))
        local = self.position(inputs.flatten(1))
        z = inputs.mean(1)+local.float()/15+signal.float()*self.scale
        return F.normalize(z,dim=1)*(16*self.scale)


class Readback(nn.Module):
    """One ordered prediction per source slot with no teacher-forced source IDs."""
    def __init__(self,lm):
        super().__init__()
        self.mlp = nn.Sequential(nn.LayerNorm(256),nn.Linear(256,512),nn.GELU(),
                                 nn.Linear(512,15*256))
        self.norm = copy.deepcopy(lm.norm).requires_grad_(True)

    def forward(self,lm,first):
        assert first.ndim==2 and first.shape[1]==256
        z = self.mlp(first.float()).reshape(len(first),15,256)
        return lm.read(self.norm(z.float()))


class Heads(nn.Module):
    def __init__(self,lm,restore,writer=None):
        super().__init__()
        self.writer = writer
        self.predict = bridge.Bridge(rms(lm.table.weight[:10000]))
        self.restore = Readback(lm) if restore else None


def fresh(kind,lm,scale=None):
    if scale is not None:
        assert kind in WRITERS
        torch.manual_seed(4405)
        sender = Writer(lm,scale)
        torch.manual_seed(4406)
        return Heads(lm,kind=='Joint',sender).cuda()
    torch.manual_seed(4407)
    return Heads(lm,True).cuda()


def body(kind,lm,sender,x):
    assert x.shape[1]==15
    h = lm.table(x)
    if sender is not None:
        return sender(h,lm.rot)
    if kind=='Recent':
        weights = torch.exp2(torch.arange(-14.,1.,device=h.device)/4)
        return (h*(weights/weights.sum())[None,:,None]).sum(1)
    assert kind in ('MeanA','MeanB')
    return h.mean(1)


def compose(first,lm,literal):
    return torch.stack([first,lm.table(literal)],1).half()


def source_wire(kind,heads,lm,x):
    return compose(body(kind,lm,heads.writer,x[:,:15]),lm,x[:,15])


def loss(logits,target):
    return F.cross_entropy(logits.float().flatten(0,1),target.flatten())


def source_objective(kind,lm):
    def objective(heads,x):
        wire = source_wire(kind,heads,lm,x)
        prediction = loss(bridge.predict(lm,heads.predict(wire),x[:,16:]),x[:,16:])
        if heads.restore is None:
            return prediction,prediction,prediction.new_zeros(())
        recovery = loss(heads.restore(lm,wire[:,0]),x[:,:15])
        return prediction+.25*recovery,prediction,recovery
    return objective


def listener_updates(heads,lm,wire,x):
    """Separate optimizers prevent reconstruction from changing the forecast adapter."""
    def objective(layer,idx):
        first = wire.index_select(0,idx)[:,0]
        return (loss(layer(lm,first),x.index_select(0,idx)[:,:15]),)
    sample = torch.arange(BATCH,device=x.device)
    forward = bridge.updater(heads.predict,lm,wire,x[:,16:],sample)
    backward = Step(heads.restore,sample,objective)
    return forward,backward


@torch.no_grad()
def pack(kind,models,sender,x,factor):
    assert x.shape[1]==16 and len(x)%BATCH==0
    lm = models['B']
    source = lm if kind in ('MeanB','Recent') else models['A']
    table = torch.empty(len(x),2,256,device=x.device,dtype=torch.half)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for window,out in zip(x.split(1024),table.split(1024),strict=True):
            ids = window[:,:15]
            first = body(kind,source,sender,ids)
            out.copy_(compose(first*factor,lm,window[:,15]))
    return table


@torch.no_grad()
def calibration(kind,models,sender,x):
    assert len(x)==4096
    source = models['B'] if kind in ('MeanB','Recent') else models['A']
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        first = body(kind,source,sender,x[:,:15])
    ref = reference(models['B'],x)
    factor = ref/rms(first)
    assert math.isfinite(factor) and factor>0
    wire = pack(kind,models,sender,x[:,:16],factor)
    assert abs(rms(wire[:,0])/ref-1)<.001
    return factor


@torch.no_grad()
def pilot(heads,lm,wire,rows):
    assert len(rows)==512 and len(wire)==512
    stats = []
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for rec in (wire,wire.roll(256,0)):
            costs,hit = [],[]
            for y,w in zip(rows.split(BATCH),rec.split(BATCH),strict=True):
                z = bridge.predict(lm,heads.predict(w),y[:,16:24])
                costs.append(loss(z,y[:,16:24]).item()/math.log(2.))
                if heads.restore is not None:
                    h = heads.restore(lm,w[:,0]).argmax(-1)
                    hit.append((h==y[:,:15]).float().mean().item())
            stats.append((sum(costs)/len(costs),sum(hit)/len(hit) if hit else None))
    a,b = stats
    return dict(bits=a[0],saving=b[0]-a[0],ordered=a[1],
                gain=a[1]-b[1] if a[1] is not None else None)


def qualified(meta):
    return meta['saving']>=.02 and (meta['gain'] is None or meta['gain']>=.02)


def damage(ids):
    assert len(ids)%2==0 and ids.shape[1]==16
    altered = ids.clone()
    altered[:,:13] = ids[:,:13].roll(len(ids)//2,0)
    return altered
