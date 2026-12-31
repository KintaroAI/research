"""F513. Replay only the addresses of an independently completed Search16."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch

import recsa_reserve as reserve
import recsa_width as base
from subword_common import HERE,load,write,digest,observations,vector

SPEC = HERE.parent/'tasks/00501-recsa-exchange.json'
MODULES = ('recsa_exchange','test_recsa_exchange','audit513')
eq = np.testing.assert_array_equal
ARMS = ('Full','Recent16','Search16','Exchange')
SEARCH = reserve.candidates


def counterpart(n):
    assert n > 0 and n % 2 == 0
    return (np.arange(n)+n//2) % n


class Schedule:
    """One batch. Store no queries, logits, hidden vectors or values."""

    def __init__(self):
        self.nodes = []
        self.current = []

    def capture(self,keys,q,times,name):
        assert name=='Search16' and len(keys)==3
        for level,ix,score,valid,kept in SEARCH(keys,q,times,name):
            assert ix.size(-1)==(64 if level==2 else 128)
            self.nodes.append((level,ix,valid,kept))
            if level==0:
                self.current.append(((ix==times[:,None])&kept).any(-1).all())
            yield level,ix,score,valid,kept

    def record(self,model,x,pos=None,check=False):
        assert not self.nodes and x.size(1)==4096
        with patch.object(reserve,'candidates',self.capture):
            result = reserve.forward(model,x,'Search16',pos,record=True,check=check)
        assert len(self.nodes)==4*16*3 and torch.stack(self.current).all()
        return result

    def replay(self,model,x,pos=None,check=False):
        # reserve.read walks layers, consecutive chunks of 256 and levels 2,1,0.
        # All target scores are newly computed, even at positions shared by queries.
        records = iter(self.nodes)

        def assign(keys,q,times,name):
            for level in (2,1,0):
                source,ix,valid,kept = next(records)
                assert level==source and ix.shape[:-1]==q.shape[:-1]
                z = (q.unsqueeze(-2)*reserve.core.gather(keys[level],ix)).sum(-1)*q.size(-1)**-.5
                yield level,ix,z,valid,kept

        with patch.object(reserve,'candidates',assign):
            result = reserve.forward(model,x,'Search16',pos,record=check,check=check)
        assert next(records,None) is None
        return result

    def leaves(self,pos):
        # Read donor trace at recipient queries, even if donor queries differed.
        layers = []
        for start in range(0,len(self.nodes),48):
            chunks = self.nodes[start+2:start+48:3]
            leaves = [ix.masked_fill(~kept,-1).short() for _,ix,_,kept in chunks]
            layers.append(torch.cat(leaves,2)[torch.arange(len(pos),device=pos.device),:,pos])
        return torch.stack(layers,1)


def interval(x):
    # Keep both directions of each swap together in every draw.
    paired = np.asarray(x).reshape(2,-1).mean(0)
    draw = np.random.default_rng(5131).integers(len(paired),size=(5000,len(paired)))
    return [float(paired.mean()),*np.quantile(paired[draw].mean(1),[.025,.975]).tolist()]


def decide(ci,threshold):
    if ci[0]<threshold:
        return 'negative'
    return 'success' if ci[1]>0 else 'inconclusive'


def summary(a):
    rows = {}
    win = {arm:base.price.wins(a[arm+'_scores']).astype(int) for arm in ARMS}
    for arm in ARMS:
        row = dict(pairs=int(win[arm].sum()),held=int((win[arm]*win['Full']).sum()),
                   first=int((a[arm+'_first']==a['tgt']).sum()),
                   bits=float(a[arm+'_bits'].mean()),correct=int((a[arm+'_choice']==a['target']).sum()))
        if arm!='Full':
            cue = (a[arm+'_leaves']==a['cue'][:,None,None,None,None]).any((2,3,4))
            row['both'] = int(cue.all(1).sum())
        rows[arm] = row
    contrasts = {}
    for arm,against in [('Search16','Exchange'),('Exchange','Recent16'),('Exchange','Full'),
                        ('Search16','Recent16'),('Search16','Full')]:
        contrasts[arm+'_'+against] = dict(
            gain=interval((win[arm]-win[against])*384),
            saving=interval((a[against+'_bits']-a[arm+'_bits']).mean(1)),
            wins=int((win[arm]>win[against]).sum()),losses=int((win[arm]<win[against]).sum()),
            changed=int((a[arm+'_choice']!=a[against+'_choice']).sum()))
    main = contrasts['Search16_Exchange']
    return dict(rows=rows,contrasts=contrasts,alignment=decide(main['gain'],20),
                cost=decide(main['saving'],.01))


def sources(args):
    setup,inputs,rows,model,_,dense = base.sources(args[:-1])
    folder = args[-1]
    parent = load(folder/'setup.json')
    assert all(parent[k]==v for k,v in setup.items())
    r = load(folder/'verified.json')
    assert r==load(folder/'scores.json') and r['setup']==digest(folder/'setup.json')
    assert r['raw']==digest(folder/'outputs.npz')
    setup['f508'] = digest(folder/'verified.json')
    setup['width_spec'] = setup['spec_sha256']
    setup['spec_sha256'] = digest(SPEC)
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    setup['code'].update({k:digest(HERE/(k+'.py')) for k in MODULES})
    with np.load(folder/'outputs.npz') as f:
        a = {k:f[k] for k in f.files if not k.startswith('Search8_')}
    for k,v in inputs.items():
        eq(a[k],v)
    for k,v in dense.items():
        eq(a['Full_'+k],v)
    assert base.price.wins(a['Full_scores']).sum()>=192
    eq(a['Search16_work'],a['Recent16_work'])
    a['stories'],a['windows'] = counterpart(384),counterpart(64)
    return setup,a,rows,model


def windows(a,model,rows,check):
    prices = []
    for i,j in enumerate(a['windows']):
        trace = Schedule()
        x,y = rows[i:i+1,:-1],rows[j:j+1,:-1]
        z,w,_ = trace.record(model,x,check=check)
        eq(w,a['Search16_work'])
        old = base.earlier.prior.replay.p.price(z[0],rows[i,1:])
        for k in ('bits','choice'):
            eq(old[k],a['Search16_'+k][i])
        out,work,_ = trace.replay(model,y,check=check)
        if check:
            eq(work,w)
            own,_,_ = trace.replay(model,x)
            assert torch.equal(z,own) and not torch.equal(z,out)
            pivot = 3101
            def edit(v):
                altered = v.clone()
                altered[:,pivot:] = (v[:,pivot:]+827)%10000
                return altered
            other = Schedule()
            other.record(model,edit(x))
            for test in (trace.replay(model,edit(y))[0],other.replay(model,y)[0]):
                assert torch.equal(test[:,:pivot],out[:,:pivot])
                assert not torch.equal(test[:,pivot:],out[:,pivot:])
            return
        prices.append(base.earlier.prior.replay.p.price(out[0],rows[j,1:]))
    for k in ('bits','choice'):
        a['Exchange_'+k] = np.stack([v[k] for v in prices])[a['windows']]
    a['Exchange_work'] = w
    print('All window prices and decisions matched. Exchange bits',a['Exchange_bits'].mean())


def stories(a,model,check):
    x = torch.tensor(a['prompts'].reshape(-1,4096).astype('i8'),device='cuda')
    pos = torch.tensor(a['q'].repeat(2),device='cuda')
    ends = torch.tensor(a['tgt'].repeat(2,axis=0),device='cuda')
    for k in ('scores','first','leaves'):
        a['Exchange_'+k] = np.empty_like(a['Search16_'+k])
    a['given'] = np.empty_like(a['Search16_leaves'])
    for i in range(0,384,2):
        j = a['stories'][i]
        s,t = slice(i*2,i*2+4),slice(j*2,j*2+4)
        trace = Schedule()
        z,w,leaf = trace.record(model,x[s],pos[s])
        eq(w,a['Search16_work'])
        given = trace.leaves(pos[t])
        a['given'][i:i+2] = given.reshape(2,2,4,4,-1).cpu().numpy()
        out,_,used = trace.replay(model,x[t],pos[t])
        assert torch.equal(used,given)
        for arm,logits,view,u,b in [('Search16',z,leaf,s,i),('Exchange',out,used,t,j)]:
            values = dict(scores=logits.double().log_softmax(-1).gather(-1,ends[u])/np.log(2),
                          first=logits.argmax(-1),leaves=view)
            for k,v in values.items():
                dest = a[arm+'_'+k][b:b+2]
                data = v.reshape(dest.shape).cpu().numpy()
                if arm=='Search16':
                    eq(dest,data)
                else:
                    dest[:] = data
        if check:
            own,_,addr = trace.replay(model,x[s],pos[s])
            assert torch.equal(z,own) and torch.equal(leaf,addr)
            # Equal donor and recipient query times produce the same donor leaves.
            # Compare donated addresses with the recipient’s own Search16 addresses.
            assert not np.array_equal(a["given"][i:i+2],a["Search16_leaves"][j:j+2])
            assert not torch.equal(out,z)
            return
        if i%64==62:
            print('Checked donor and recipient through story',i+2)
    eq(a['Exchange_leaves'],a['given'][a['stories']])


@torch.no_grad()
def main(mode,out,*args):
    torch.set_float32_matmul_precision('highest')
    setup,a,rows,model = sources(args)
    out.mkdir(exist_ok=True,parents=True)
    path = out/'setup.json'
    check = mode=='preflight'
    if not check:
        saved = load(path)
        assert all(saved[k]==v for k,v in setup.items()) and not any(o['value'] for o in saved['observations'])
    initial = vector(model)
    windows(a,model,rows,check)
    stories(a,model,check)
    assert torch.equal(vector(model),initial)
    if check:
        from test_recsa_exchange import gates
        gates()
        setup['observations'] = observations(SPEC,dict(archive=(0,384),windows=(0,64),
                           identity=(0,2),isolation=(0,2),prefix=(0,4096),gates=(0,4)))
        write(path,setup)
        print('Prices, self-replay, prefix coverage, independent suffix edits and decision gates passed')
        return
    assert all(np.isfinite(v).all() for v in a.values())
    f = out/'outputs.npz'
    if mode=='run':
        with f.open('xb') as handle:
            np.savez(handle,**a)
    else:
        with np.load(f) as saved:
            assert set(saved.files)==set(a)
            for k,v in a.items():
                eq(saved[k],v,strict=True)
    scores = summary(a)
    write(out/('scores.json' if mode=='run' else 'verified.json'),
          dict(**scores,raw=digest(f),setup=digest(path)))
    print(scores['contrasts']['Search16_Exchange'],scores['alignment'],scores['cost'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
