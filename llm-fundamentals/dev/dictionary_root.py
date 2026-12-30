"""F291. Sixty-four 12-bit decisions across two 256-wide slots."""
import math
import numpy as np
import torch

from subword_codec import pack,unpack,unit
from subword_model import FIRST
from subword_tree import Tree
import trit_wire

GROUPS = 32
ARMS = ('Fixed','Learned','Hybrid')


def serialize(ids):
    assert ids.shape[1:]==(2,GROUPS)
    return pack(ids.transpose(0,2,1).reshape(-1,2)).reshape(len(ids),96)


def parse(packet):
    assert packet.shape==(len(packet),96)
    return unpack(packet.reshape(-1,3)).reshape(-1,GROUPS,2).transpose(0,2,1)


def replace(packet,slot):
    ids = parse(packet).copy()
    ids[:,slot] = np.roll(ids[:,slot],len(ids)//2,axis=0)
    return serialize(ids)


@torch.no_grad()
def choose(x,table):
    """Equivalent to cosine for nonzero groups. A zero group selects row zero."""
    dot = torch.bmm(x.reshape(-1,GROUPS,8).transpose(0,1),table.permute(1,2,0))
    return dot.argmax(-1).T.reshape(len(x),2,GROUPS)


class Dictionary(Tree):
    def __init__(self,policy):
        super().__init__('Mean')
        assert policy in ARMS
        self.policy = policy
        self.register_buffer('group',torch.arange(GROUPS),persistent=False)

    def chunks(self):
        t = self.base.table.weight[FIRST:].reshape(4096,GROUPS,8)
        return unit(t if self.policy=='Learned' else t.detach())

    def lookup(self,table,ids):
        return (table[ids,self.group].flatten(-2)/math.sqrt(GROUPS)).half().float()

    def convert(self,x):
        if self.policy=='Hybrid':
            return trit_wire.channel(x,self.policy)
        with torch.autocast(x.device.type,enabled=False):
            table = self.chunks()
            y = self.lookup(table,choose(x,table))
            return y+(x-x.detach())

    def tree(self,ids):
        values = super().tree(ids)
        values[-1] = self.convert(values[-1])
        return values


def fresh(path,policy):
    model = Dictionary(policy)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return model.cuda()
