"""F630. Four unassigned input slots, paired state supervision and order controls."""
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from memory_reader import START
from .audit import require

LAYERS = (12,24,36)
TRAIN = ("train.npy","train_ids.npy","table.npy")


def configure():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(630)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def snapshot(reader):
    require(all(not p.requires_grad and p.grad is None for p in reader.net.parameters()),
            "frozen model gradient")
    return tuple((id(p),p._version) for p in reader.net.parameters())


def order(samples):
    groups = np.asarray(samples,dtype=np.int64)
    return (groups[:,None]*4+np.array([0,2,1,3])).reshape(-1)


class Prefix(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean",torch.zeros(768))
        self.register_buffer("std",torch.ones(768))
        self.register_buffer("rms",torch.ones(()))
        self.net = nn.Sequential(nn.Linear(768,256),nn.GELU(),nn.Linear(256,8192))

    def forward(self,x):
        slots = self.net((x-self.mean)/self.std).reshape(len(x),4,2048)
        return slots * (self.rms/slots.square().mean(-1,keepdim=True).clamp_min(1.e-12).sqrt())


def fresh(prior):
    data,ids,table = [np.load(prior/f,allow_pickle=False) for f in TRAIN]
    torch.manual_seed(630)
    net = Prefix()
    net.mean.copy_(torch.as_tensor(data.mean(0,dtype=np.float64)))
    net.std.copy_(torch.as_tensor(data.std(0,dtype=np.float64)))
    energy = np.mean(np.square(table,dtype=np.float64),1)
    net.rms.fill_(float(np.sqrt(energy[np.searchsorted(np.unique(ids),ids)].mean())))
    require(net.std.min().item()>0 and net.rms.item()>0,"training scale")
    return net.cuda()


def optimizer(net):
    return torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=.01)


@lru_cache(maxsize=1)
def frame(reader):
    return reader.embed(reader.tokens([START])),reader.embed(torch.tensor([[624]],device="cuda"))


def compose(reader,slots):
    first,stop = frame(reader)
    return torch.cat([first.expand(len(slots),-1,-1),slots.bfloat16(),
                      stop.expand(len(slots),-1,-1)],dim=1)


def states(reader,inputs,by_id=False):
    kwargs = {"input_ids":inputs} if by_id else {"inputs_embeds":inputs}
    value = reader.net.model(**kwargs,output_hidden_states=True,use_cache=False)
    hs = value.hidden_states
    require(len(hs)==37 and hs[36].shape[-1]==2048,"unexpected reader")
    return torch.stack([hs[i][:,-1] for i in LAYERS],dim=1).float()


def project(reader,net,x):
    return states(reader,compose(reader,net(x)))


def axes(ordered):
    a,b = ordered[0::2],ordered[1::2]
    return (a+b)*.5,(a-b)*.5


def scales(ordered):
    center,diff = axes(ordered)
    return torch.stack([(center-center.mean(0)).square().mean((0,2)),diff.square().mean((0,2))])


def objective(output,target,scale,damage=False):
    now,change = axes(output)
    mean,delta = axes(target)
    center = ((now-mean).square().mean((0,2))/scale[0]).mean()
    first = (change-delta).square()
    other = (change-(-delta if damage else delta)).square()
    direction = (.5*(first+other).mean((0,2))/scale[1]).mean()
    return .5*(center+direction),center,direction


def direction_sign(output,target,scale):
    _,x = axes(output)
    _,t = axes(target)
    return ((x*t).mean(-1)/scale[1]).mean(-1).reshape(-1,2)


def margins(target):
    # Reversal direction indexed by pair, color, verb, layer and hidden coordinate.
    d = axes(target)[1].reshape(84,8,2,3,2048)
    others = (d.sum(dim=1,keepdim=True)-d)/7
    sims = nn.functional.cosine_similarity(d,others,dim=-1)
    return sims.reshape(-1,2,3)
