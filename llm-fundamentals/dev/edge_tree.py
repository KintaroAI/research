"""F298. Compare packed boundaries on a complete binary tree."""
import math

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

import audit280
from subword_codec import payload, restore
from subword_tree import Tree, BATCH
import trit_wire as hard

ARMS = ('Root','Up','Both')
FORMAT = 'Hybrid'


def discrete(policy,operation,d):
    assert policy in ARMS and operation in ('write','read')
    assert 0 <= d <= (3 if operation=='write' else 2)
    return (d==3 or policy!='Root') if operation=='write' else policy=='Both'


class Edges(Tree):
    def __init__(self,policy):
        assert policy in ARMS
        super().__init__('Mean')
        self.policy = policy

    def edge(self,x,operation,d):
        return hard.channel(x,FORMAT) if discrete(self.policy,operation,d) else x

    def encode(self,ids):
        return self.edge(super().encode(ids),'write',0)

    def merge(self,children,d):
        return self.edge(super().merge(children,d),'write',d)

    def expand(self,parents,d):
        return self.edge(super().expand(parents,d),'read',d-1)


def fresh(src,name):
    m = Edges(name)
    m.load_state_dict(torch.load(src,weights_only=True,map_location='cpu'))
    return m.cuda()


def encode_bytes(x,compact,check=False):
    if not compact:
        return payload(x.detach().cpu().numpy())
    packet = hard.pack(x,FORMAT)
    if check:
        np.testing.assert_array_equal(packet,audit280.pack_reference(x.cpu().numpy(),FORMAT))
    return packet


def decode_bytes(p,device,check=False):
    assert p.dtype==np.uint8 and p.ndim==2
    if p.shape[1]==1024:
        return restore(p,device)
    assert p.shape[1]==96
    if check:
        return torch.as_tensor(audit280.unpack_reference(p,FORMAT),device=device)
    return hard.unpack(p,FORMAT,device)


def written(m,x,check=False):
    """Use the unrounded outputs exactly once, prior to transport on each edge."""
    y = Tree.encode(m,x.reshape(-1,8))
    packets = []
    for d in range(4):
        if d:
            y = Tree.merge(m,decode_bytes(packets[-1],x.device,check),d)
        packets.append(encode_bytes(y,discrete(m.policy,'write',d),check))
    return packets


def opened(m,packet,d,check=False):
    """One real packet input per subtree. Never consult its actual children."""
    device = m.queries.device
    y = decode_bytes(packet,device,check)
    trace = {}
    for k in range(d-1,-1,-1):
        child = Tree.expand(m,y,k+1)
        p = encode_bytes(child,discrete(m.policy,'read',k),check)
        # The actual traffic is FP16 on Root and Up. Use a projection
        # onto the 96-byte grid only for a like-for-like child diagnostic.
        trace[k] = p if p.shape[1]==96 else encode_bytes(child,True,check)
        y = decode_bytes(p,device,check)
    return m.read(y),trace


@torch.no_grad()
def evaluate(m,ids,check=False):
    chunks = []
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda',dtype=torch.bfloat16):
        for x in torch.tensor(ids,device='cuda').split(BATCH):
            assert len(x)==BATCH
            packets = written(m,x,check)
            row = {}
            for d,p in enumerate(packets):
                row['write'+str(d)] = (p if p.shape[1]==96 else
                                      encode_bytes(decode_bytes(p,'cuda'),True,check))
                logits,trace = opened(m,p,d,check)
                row['choice'+str(d)] = logits.argmax(-1).reshape(BATCH,64).cpu().numpy().astype('<u2')
                if d==3:
                    row.update({'expand'+str(k):a for k,a in trace.items()})
                    z = logits.flatten(0,1).double()
                    if check:
                        cost = z.logsumexp(-1)-z.gather(1,x.reshape(-1,1)).squeeze(-1)
                    else:
                        cost = F.cross_entropy(z,x.flatten(),reduction='none')
                    row['cost'] = cost.reshape(BATCH,64).cpu().numpy()/math.log(2)
            chunks.append(row)
        result = {k:np.concatenate([r[k] for r in chunks]) for k in chunks[0]}
        root = result['write3']
        for label,p in [('donor',np.roll(root,len(root)//2,axis=0)),
                        ('left',hard.swap(root,FORMAT,0)),('right',hard.swap(root,FORMAT,1))]:
            pred = [opened(m,chunk,3,check)[0].argmax(-1).reshape(BATCH,64)
                    for chunk in np.split(p,len(p)//BATCH)]
            result[label] = torch.cat(pred).cpu().numpy().astype('<u2')
    return result
