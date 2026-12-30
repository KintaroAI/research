"""F272. Communicate with every child via four discrete symbols per slot."""
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel, SDPBackend

import audit272
from subword_bits import divergence
from subword_common import (HERE, Step, bind, cosine, digest, fingerprint, load,
                            observations, stream, vector, write)
from subword_codec import unit
from subword_model import FIRST, WORDS, WIDTH
from subword_rate import Grouped,serialize,deserialize
from subword_tree import BATCH
from subword_recursion import panel

SPEC = HERE.parent/'tasks/00260-subword-categorical.json'


class Categorical(Grouped):
    def __init__(self):
        super().__init__(4)
        self.levels = nn.Parameter(torch.randn(3,WIDTH)*.005)
        self.queries = nn.Parameter(torch.randn(4,WIDTH)*.02)

    def exchange(self,x,prompt,d):
        h = torch.cat([.32*x,prompt.expand(len(x),-1,-1)],dim=1)
        return self.base.hidden(h+self.levels[d-1])[:,x.size(1):]

    def choose(self,h):
        with torch.autocast(h.device.type,enabled=False):
            table = self.chunks()
            query = unit(h.reshape(-1,4,64))
            scores = torch.bmm(query.transpose(0,1),table.permute(1,2,0))
            logits = 16*scores.permute(1,0,2).reshape(-1,2,4,4096)
            ids = logits.argmax(-1)
            vector = table[ids,self.g].flatten(-2)/2
            return ids,vector+(h-h.detach()),logits

    def merge(self,x,d):
        h = self.exchange(x.reshape(-1,4,WIDTH),self.base.table.weight[WORDS:FIRST],d)
        return self.choose(unit(h))

    def expand(self,x,d):
        h = self.exchange(x,self.queries,d)
        return self.choose(unit(h.reshape(-1,2,WIDTH)))

    def tree(self,ids):
        records = [self.choose(self.requests(ids.reshape(-1,8)))]
        for d in (1,2,3):
            records.append(self.merge(records[-1][1],d))
        return records


def objective(model,batch):
    nodes = model.tree(batch)
    spread = torch.stack([divergence(row[2]/32) for row in nodes]).mean()
    current = nodes[-1][1]
    local = []
    for d in (3,2,1):
        _,values,logits = model.expand(current,d)
        ids,clean,_ = nodes[d-1]
        local.append(F.cross_entropy(logits[:len(ids)].reshape(-1,4096),ids.flatten()))
        current = torch.cat((clean,values))
    logits = model.read(current).float()
    costs = F.cross_entropy(logits.flatten(0,1),batch.flatten().repeat(4),reduction='none')
    text = costs.view(4,-1).mean(1)
    child = torch.stack(local).mean()
    return text.mean()+.1*child+.1*spread,*text.unbind(),child,spread


def fresh(f264):
    torch.manual_seed(2721)
    model = Categorical()
    missing,extra = model.load_state_dict(torch.load(f264/'G4.pt',map_location='cpu',weights_only=True),
                                         strict=False)
    assert set(missing)=={'levels','queries'} and not extra
    return model.cuda()


def packet(x):
    return serialize(x.cpu().numpy())


def restored(wire,replay):
    if replay:
        return torch.tensor(audit272.inverse(wire),device='cuda',dtype=torch.int64)
    return deserialize(wire,'cuda')


@torch.no_grad()
def send(model,ids):
    buckets = [[] for _ in range(4)]
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for row in torch.as_tensor(ids,device='cuda').split(BATCH):
            for group,(idx,_,_) in zip(buckets,model.tree(row),strict=True):
                group.append(idx)
    return {f'wire{d}':packet(torch.cat(parts)) for d,parts in enumerate(buckets)}


@torch.no_grad()
def receive(model,wire,depth,targets=None,replay=False):
    """At each expansion discard all features and restore hard IDs from bytes."""
    hops = {}
    current = restored(wire,replay)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        for d in range(depth,0,-1):
            parts = []
            for row in current.split(BATCH*(8>>d)):
                idx,_,_ = model.expand(model.values(row),d)
                parts.append(idx)
            wire = hops[f'down{depth}{d-1}'] = packet(torch.cat(parts))
            current = restored(wire,replay)
        preds,costs = [],[]
        for i,row in enumerate(current.split(BATCH*8)):
            logits = model.read(model.values(row))
            preds.append(logits.argmax(-1).reshape(-1,64))
            if targets is not None:
                y = torch.as_tensor(targets[i*BATCH:(i+1)*BATCH],device='cuda').flatten()
                z = logits.flatten(0,1).double()
                if replay:
                    loss = z.logsumexp(1)-z.gather(1,y[:,None]).flatten()
                else:
                    loss = F.cross_entropy(z,y,reduction='none')
                costs.append(loss.reshape(-1,64)/math.log(2))
    pred = torch.cat(preds).cpu().numpy().astype('<u2')
    return pred,hops,torch.cat(costs).cpu().numpy() if costs else None


def evaluate(model,ids,quick=False,prior=None):
    raw = send(model,ids)
    if prior:
        for k in raw:
            np.testing.assert_array_equal(raw[k],prior[k])
            raw[k] = prior[k]
    p,z,donors,perf = [],[],[],[]
    for d in range(4):
        wire = raw[f'wire{d}']
        pred,hops,cost = receive(model,wire,d,None if quick else ids,bool(prior))
        raw.update(hops)
        donor = receive(model,np.roll(wire,len(wire)//2,axis=0),d,replay=bool(prior))[0]
        np.testing.assert_array_equal(donor,np.roll(pred,len(ids)//2,axis=0))
        perf.append(dict(acc=float((pred==ids).mean()),donor=float((donor==ids).mean())))
        p.append(pred)
        z.append(cost)
        donors.append(donor)
    if quick:
        return perf
    raw.update(pred=np.stack(p),loss=np.stack(z),donor=np.stack(donors),ids=ids)
    return raw


def preflight(out,setup,f257,f264):
    model = fresh(f264)
    prior = np.load(f264/'G4.npz')
    source = prior['ids'][:256].astype('i8').reshape(BATCH,64)
    checkpoints = send(model,source)
    np.testing.assert_array_equal(prior['wire'][:256],checkpoints['wire0'])
    original = receive(model,checkpoints['wire0'],0)[0].reshape(-1,8)
    np.testing.assert_array_equal(prior['pred'][0,:256],original)
    alt = source.copy()
    alt[:,32:] = (alt[:,32:]+4001)%10000
    changed = send(model,alt)
    assert not np.array_equal(checkpoints['wire3'],changed['wire3'])
    source.fill(0)
    for d in range(4):
        k = f'wire{d}'
        packet0 = checkpoints[k]
        if d<3:
            a,b = (r[k].reshape(BATCH,2,-1) for r in (checkpoints,changed))
            assert np.array_equal(a[:,0],b[:,0]) and not np.array_equal(a[:,1],b[:,1])
            toy = np.arange(64).reshape(-1,8<<d)
            assert np.array_equal(toy.reshape(-1,16<<d).reshape(toy.shape),toy)
            assert not np.any(toy.reshape(-1,2,toy.shape[-1])[:,::-1].reshape(toy.shape)==toy)
        p,edges,_ = receive(model,packet0,d)
        donor = np.roll(packet0,len(packet0)//2,axis=0)
        other,_,_ = receive(model,donor,d,replay=True)
        np.testing.assert_array_equal(np.roll(p,BATCH//2,axis=0),other)
        for w in [packet0,*edges.values()]:
            assert np.array_equal(audit272.inverse(w),deserialize(w,'cpu').numpy())
    with torch.no_grad():
        ids = torch.arange(4096,device='cuda').reshape(-1,1,1).expand(-1,2,4)
        chunk = unit(model.base.table.weight[FIRST:].reshape(-1,4,64))
        y = model.values(ids)*2
        assert torch.equal(y[:,0],chunk.flatten(1)) and torch.equal(y[:,0],y[:,1])
        # Several G4 rows are closer than the precision of an FP32 dot
        # product. Compare against the original chooser in production
        # precision, and require exact self-selection independently in FP64.
        got = []
        for part in y.split(BATCH):
            hard,lookup,_ = model.choose(part/2)
            old,original,_ = model.quantize(part/2)
            assert torch.equal(hard,old) and torch.equal(lookup,original)
            got.append(hard[:,0])
        close = []
        for j in range(4):
            x = F.normalize(chunk[:,j].double(),dim=-1)
            sim = x @ x.T
            assert torch.equal(sim.argmax(1),ids[:,0,0])
            best = sim.fill_diagonal_(0).max(1).values
            close.append(int((best>1-1e-6).sum()))
        mismatches = (torch.cat(got)!=ids[:,0]).sum(0).tolist()
        print('G4 near ties',close,'FP32 self lookup changes',mismatches)
        setup['near'] = dict(close=close,changed=mismatches)
    batch = torch.tensor(panel(f257,'validation')[:BATCH],device='cuda')
    before = vector(model)
    step = Step(model,batch,objective)
    assert torch.equal(before,vector(model))
    assert step.opt.state and all(not v.any() for s in step.opt.state.values() for v in s.values())
    for rate in (0.,.00001):
        v = step(batch,torch.tensor(rate,device='cuda'))
        assert torch.isfinite(v).all() and v[1]>0
        assert torch.equal(before,vector(model))==(rate==0)
    assert model.levels.grad.norm(dim=1).min()>0 and model.queries.grad.norm(dim=1).min()>0
    assert model.base.table.weight.grad[FIRST:].view(-1,4,64).norm(dim=(0,2)).min()>0
    assert model.base.table.weight.grad[WORDS:FIRST].norm(dim=1).min()>0
    n = dict(prior=1,leaf=256,oracle=3,suffix=3,erase=4,lookup=4,gradient=4,updates=2)
    setup.update(observations=observations(SPEC,{k:(0,v) for k,v in n.items()}))
    print('prior leaves and gradient checks passed')
    write(out/'setup.json',setup)


def train(out,model,rows,starts,lr,val):
    ix,rates = [torch.as_tensor(a,device='cuda') for a in (starts,lr)]
    step = Step(model,rows[ix[0]].long(),objective)
    history = {}
    log = torch.empty((30000,8),device='cuda')
    start = time.monotonic()
    for i in range(30001):
        if i:
            log[i-1].copy_(step(rows[ix[i-1]].long(),rates[i-1]))
        if i and i%100==0:
            assert torch.isfinite(log[i-100:i]).all()
            if i%1000==0 or i==100:
                print(i,float(log[i-100:i,0].mean()),time.monotonic()-start)
        if i in (0,500,2000,5000,10000,20000,30000):
            h = history[str(i)] = evaluate(model,val,quick=True)
            print(i,[round(v['acc'],5) for v in h],[round(v['donor'],5) for v in h])
            if i==10000 and audit272.stop(history):
                break
    torch.save(model.state_dict(),out/'terminal.pt')
    np.savez(out/'updates.npz',starts=starts[:i],rates=lr[:i],log=log[:i].cpu().numpy())
    return dict(history=history,steps=i,seconds=time.monotonic()-start,
                weights=digest(out/'terminal.pt'),log=digest(out/'updates.npz'))


def main(mode,out,f257,f264):
    setup = bind(f257,SPEC,['subword_tree','subword_codec','subword_recursion','subword_bits',
                            'subword_rate','subword_categorical','audit272','test_subword_categorical'])
    assert '3090' in setup['device']
    prior = load(f264/'verified.json')
    assert prior==load(f264/'scores.json') and prior['setup']==digest(f264/'setup.json')
    meta = load(f264/'setup.json')
    assert prior['arms']['G4']['passes'] and meta['f257']==setup['f257']
    for m,h in meta['code'].items():
        assert digest(HERE/(m+'.py'))==h
    for file,key in [('G4.pt','weights'),('G4.npz','raw')]:
        assert digest(f264/file)==prior['updates']['G4'][key]
    source = stream(f257,'train')
    starts = np.random.default_rng(2721).integers(len(source)-63,size=(30000,BATCH))
    rates = cosine(30000,1000,.00015)
    common = int(np.bincount(source).argmax())
    setup.update(f264=digest(f264/'verified.json'),starts=fingerprint(starts),common=common)
    out.mkdir(parents=True,exist_ok=True)
    if mode=='preflight':
        return preflight(out,setup,f257,f264)
    known = load(out/'setup.json')
    assert known.pop('observations') and known.pop('near') and known==setup
    ids = panel(f257,'report')
    model = fresh(f264)
    if mode=='run':
        assert not (out/'terminal.pt').exists()
        initial = evaluate(model,ids,quick=True)
        rows = torch.tensor(np.asarray(source),device='cuda',dtype=torch.int32).unfold(0,64,1)
        steps = train(out,model,rows,starts,rates,panel(f257,'validation'))
        raw = evaluate(model,ids)
        raw['table'] = model.chunks().detach().cpu().numpy()
        np.savez(out/'results.npz',**raw)
        levels = audit272.measure(raw,common)
        result = dict(setup=digest(out/'setup.json'),initial=initial,training=steps,levels=levels,
                      raw=digest(out/'results.npz'),decision=audit272.decision(levels))
        write(out/'scores.json',result)
    else:
        assert mode=='verify'
        result = load(out/'scores.json')
        assert evaluate(model,ids,quick=True)==result['initial']
        model.load_state_dict(torch.load(out/'terminal.pt',map_location='cpu',weights_only=True))
        prev = dict(np.load(out/'results.npz'))
        replay = evaluate(model,ids,prior=prev)
        replay['table'] = model.chunks().detach().cpu().numpy()
        assert set(prev)==set(replay)
        for k,row in replay.items():
            if k!='loss':
                np.testing.assert_array_equal(row,prev[k])
        worst = float(np.max(np.abs(prev['loss']-replay['loss'])))
        assert worst<=1e-5
        write(out/'agreement.json',dict(loss=worst))
        write(out/'verified.json',result)
    print(result['decision'])


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
