"""F262. Three ways to train a pair of hard 12-bit choices."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

import subword_slots as slots
from subword_codec import Codec, BATCH, pack, unpack, unit
from subword_common import HERE, bind, digest, fingerprint, load, observations, stream, vector, write
from subword_model import FIRST

SPEC = HERE.parent/'tasks/00250-subword-bits.json'
NAMES = ('Direct','Spread','Bits')


def divergence(scores):
    p = (scores*32).softmax(-1).mean(0)
    return (p*(p.clamp_min(1.e-30)*p.shape[-1]).log()).sum(-1).mean()


class Discrete(Codec):
    def __init__(self,kind):
        assert kind in NAMES
        super().__init__('Hard')
        self.kind = kind
        self.register_buffer('powers',2**torch.arange(12),persistent=False)

    def signs(self,ids):
        return 2.*((ids[...,None] & self.powers)!=0).float()-1.

    def combine(self,signs):
        with torch.autocast(signs.device.type,enabled=False):
            return unit(signs @ self.base.table.weight[FIRST:FIRST+12])

    def values(self,message):
        if self.kind=='Bits':
            return self.combine(self.signs(message))
        return super().values(message)

    def quantize(self,h):
        with torch.autocast(h.device.type,enabled=False):
            if self.kind=='Bits':
                z = h[...,:12]
                ids = ((z>=0).long()*self.powers).sum(-1)
                soft = (16*z).tanh()
                q = self.combine(self.signs(ids)+(soft-soft.detach()))
                return ids,q,h.new_zeros(())
            table = self.dictionary()
            scores = h.float() @ table.T
            ids = scores.argmax(-1)
            q = F.embedding(ids,table)+(h-h.detach())
            cost = .1*divergence(scores) if self.kind=='Spread' else h.new_zeros(())
            return ids,q,cost


def fresh(kind):
    torch.manual_seed(slots.SEED)
    return Discrete(kind).cuda()


def useful(a):
    return (a['clean']['acc']-a['shuffle']['acc']>=.1 and a['top']<=.05
            and all(a['clean']['acc']-a[k]['acc']>=.02 for k in ('first','second')))


def preflight(out,setup,f257,f259):
    val = slots.panel(f257,'validation')
    xy = torch.as_tensor(val[:2*BATCH],device='cuda')
    assert divergence(torch.zeros(12,2,4096))==0
    concentrated = torch.zeros(12,2,4096)
    concentrated[:,:,0] = 1
    assert divergence(concentrated)>8
    ids = np.column_stack((np.arange(4096),4095-np.arange(4096)))
    np.testing.assert_array_equal(unpack(pack(ids)),ids)
    index = torch.tensor(ids,device='cuda')
    signatures = {}
    for name in NAMES:
        model = fresh(name)
        assert fingerprint(vector(model).cpu().numpy())==load(f259/'setup.json')['initial']
        with torch.no_grad():
            if name=='Bits':
                h = torch.zeros((4096,2,256),device='cuda')
                h[...,:12] = model.signs(index)
                assert torch.equal(model.quantize(unit(h))[0],index)
            assert torch.equal(model.values(index),model.values(torch.tensor(unpack(pack(ids)),device='cuda')))
            assert model.values(index).isfinite().all()
        signatures[name] = slots.check_arm(model,xy)
        if name=='Bits':
            assert model.base.table.weight.grad[FIRST+12:].count_nonzero()==0
        print(name,signatures[name])
    assert signatures['Direct']==signatures['Spread']==load(f259/'setup.json')['signatures']['Hard']
    values = dict(prior=1,order=256,wire=4096,isolation=3,penalty=2,lookup=3,gradients=3,updates=6)
    setup.update(signatures=signatures,observations=observations(SPEC,{k:(0,n) for k,n in values.items()}))
    write(out/'setup.json',setup)


def main(mode,out,f257,f259):
    setup = bind(f257,SPEC,['subword_bits','subword_codec','subword_slots','audit259','audit262',
                            'test_subword_bits'])
    assert '3090' in setup['device']
    old = load(f259/'verified.json')
    up = load(f259/'setup.json')
    assert old==load(f259/'scores.json') and old['setup']==digest(f259/'setup.json')
    assert up['f257']==setup['f257'] and old['arms']['Hard']['top']==1
    assert all(digest(HERE/(m+'.py'))==h for m,h in up['code'].items())
    train = stream(f257,'train')
    starts,lr = slots.schedule(len(train),10000,slots.SEED)
    path = f259/'Hard-updates.npz'
    assert digest(path)==old['updates']['Hard']['log']
    with np.load(path) as a:
        np.testing.assert_array_equal(a['starts'],starts[:5000])
        np.testing.assert_array_equal(a['rates'],lr[:5000])
    setup.update(f259=digest(f259/'verified.json'),starts=fingerprint(starts))
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        return preflight(out,setup,f257,f259)
    prior = load(out/'setup.json')
    assert prior.pop('signatures') and prior.pop('observations') and prior==setup
    ids = slots.panel(f257,'report')
    if mode=='run':
        assert not list(out.glob('*.pt'))
        x = torch.tensor(np.asarray(train),device='cuda',dtype=torch.int32)
        val = slots.panel(f257,'validation')
        arms,updates = {},{}
        for name in NAMES:
            model = fresh(name)
            u = updates[name] = slots.train(out,name,model,x,val,starts,lr)
            a = arms[name] = slots.save_panel(out,name,model,ids,u)
            print(name,a['clean'],a['pairs'],a['occupied'])
        answer = 'success' if any(map(useful,arms.values())) else 'negative'
        result = dict(arms=arms,updates=updates,decision=answer,setup=digest(out/'setup.json'))
        write(out/'scores.json',result)
    else:
        assert mode=='verify'
        result = load(out/'scores.json')
        diff = {k:slots.replay(out,k,fresh(k),ids,result['updates'][k]) for k in NAMES}
        print(diff)
        write(out/'agreement.json',diff)
        write(out/'verified.json',result)
    print(result['decision'])


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
