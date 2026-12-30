"""F372. CPU recount from the saved child messages and fit weights."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer

from audit257 import digest,load
from audit363 import projected
from subword_common import fingerprint

HERE=Path(__file__).resolve().parent
SPEC=HERE.parent/'tasks/00360-subword-binding.json'
eq=np.testing.assert_array_equal
near=np.testing.assert_allclose
NAMES='Jack Bob Jim Dan Bill Joe Alex John Henry Adam Matt Harry Paul Ray Fred Leo'.split()
LEARNED=('Matched','Initial','Displaced')


def sources(root,panels,data,counts):
    f=root/'exp_00368/001_attachments'
    assert load(f/'verified.json')['raw']['inputs']==digest(f/'inputs.npz')
    with np.load(f/'inputs.npz') as z:
        known=z['ids'].reshape(256,2,8)
    eq(known,panels['Original'])
    tok=Tokenizer.from_file(str(root/'exp_00257/001_corpus/tokenizer.json'))
    for j,row in enumerate(panels['Fresh']):
        eq(row[:,1:],known[j//64*16+j%8,:,1:])
        who=[tok.decode([int(k)]).strip() for k in row[:,0]]
        pair=NAMES[2*(j//8%8):2*(j//8%8)+2]
        assert who==(pair[::-1] if (j%4 in (1,2)) else pair)
    eq(panels['Shift'][:,:,0],panels['Fresh'][:,:,-1])
    eq(panels['Shift'][:,:,1:],panels['Fresh'][:,:,:-1])
    blocked=set(panels['Fresh'].ravel())|set(known.ravel())
    eq(sorted(blocked),data['blocked'])
    assert len(blocked)==counts['blocked']
    held=set(data['unseen'])
    assert len(held)==256 and blocked.isdisjoint(held)
    assert held.isdisjoint(data['train'].ravel())
    assert set(data['pilot'][...,0].ravel())<=held
    for key,index,count in (('train','pairs','targets'),('pilot','probe','pilot')):
        x=data[key]
        assert blocked.isdisjoint(x.ravel())
        assert len(set(x[...,0].ravel()))==counts[count]
        for (a,b),y in zip(x,data[index],strict=True):
            rows={k:i for i,k in enumerate(b[:,0])}
            assert len(rows)==len(a)
            eq([rows[k] for k in a[:,0]],y)
            assert set(rows).isdisjoint(np.r_[a[:,1:],b[:,1:]].ravel())


def headout(weights,k,packet):
    x=torch.from_numpy(packet).float()
    t=lambda key:torch.from_numpy(weights[key])
    x=(x-t('mean'))/t('sd')
    for i in (0,2):
        w,b=[t(k+'-'+str(i)+'.'+a) for a in ('weight','bias')]
        x=F.linear(x,w,b)
        if i==0:
            x=F.gelu(x)
    return (x/x.norm(dim=-1,keepdim=True)).numpy()


def fits(a,c,v,d,pilot):
    near(c['train'].mean(0,dtype=float),a['mean'],atol=1e-8)
    near(c['train'].std(0,dtype=float),a['sd'],atol=1e-8)
    for k in LEARNED:
        if k!='Initial':
            log=a[k+'-log']
            assert log.shape==(1024,3) and np.isfinite(log).all()
            eq(np.sort(log[:,0].reshape(4,256)),np.tile(np.arange(256),(4,1)))
            near(log[:,1],.00015+.000675*(1+np.cos(np.arange(1024)*np.pi/1023)),atol=1e-14)
            assert (log[:,2]>=0).all()
        for field,x in ((k,v['packet']),(k+'-pilot',c['pilot'])):
            near(a[field],headout(a,k,x),atol=2e-6)
    eq(a['Matched-log'][:,:2],a['Displaced-log'][:,:2])
    for k in (*LEARNED,'Raw'):
        x=(a[k+'-pilot'] if k!='Raw' else c['pilot']).astype(float).reshape(32,2,64,-1)
        x/=np.linalg.norm(x,axis=-1,keepdims=True)
        wins=[]
        ties=0
        for (left,right),truth in zip(x,d['probe']):
            for y,z in zip(left,truth):
                dot=right@y
                tied=np.flatnonzero(dot.max()-dot<=1e-9)
                wins.append(int(z in tied)/len(tied))
                ties+=int(len(tied)>1)
        assert pilot[k]['ties']==ties
        near(pilot[k]['rate'],np.mean(wins),atol=1e-15)


def one(x,y):
    return .5 if abs(x-y)<=1e-9 else float(y>x)


def recount(z,k,expected,content,addresses,subject):
    n=len(subject)
    scores=np.zeros((2*n,2))
    sims=np.zeros((2*n,2,2))
    direct=k in ('First','Supplied')
    actors=np.zeros((2*n,2))
    swaps=np.zeros((2*n,2))
    if not direct:
        addresses=addresses.astype(float)
        addresses/=np.linalg.norm(addresses,axis=2,keepdims=True)
    content=content.astype(float)
    content/=np.linalg.norm(content.reshape(n,-1),axis=1)[:,None,None]
    for i in range(2*n):
        pair=i//16*8
        query=pair+i//4%4*2+i%2
        left=addresses[query]
        for h in range(2):
            candidate=pair+4*(1-i//8%2)+2*(i//2%2)+h
            right=addresses[candidate]
            compare=left[:,None]==right if direct else left@right.T
            costs=sims[i,h]
            costs[:]=np.trace(compare),np.trace(compare[:,::-1])
            p=swaps[i,h]=one(*costs)
            actors[i,h]=1-p if subject[query,0]==subject[candidate,0] else p
            vv=content[query]@content[candidate].T
            scores[i,h]=(1-p)*np.trace(vv)+p*np.trace(vv[:,::-1])
    pick=np.array([one(*row) for row in scores])
    hit=np.where(np.arange(2*n)%2,pick,1-pick)
    for field,value in dict(swap=swaps,pick=pick,actor=actors,hit=hit).items():
        eq(value,z[k+'-'+field])
    near(sims,z[k+'-sim'],rtol=0,atol=1e-12)
    near(scores,z[k+'-value'],rtol=0,atol=1e-12)
    aligned=np.isin(np.arange(2*n)%8,[0,1,6,7])
    assert expected['n']==2*n
    for label,ties,x in (('rate','ties',hit),('actor','unsure',actors)):
        assert x.mean()==expected[label] and (x==.5).sum()==expected[ties]
        stem='' if label=='rate' else 'actor_'
        eq(expected[stem+'orders'],[x[aligned].mean(),x[~aligned].mean()])
        eq(expected[stem+'words'],[r.mean() for r in np.split(x,8)])


def blocked(setup,out,root):
    assert not any((out/name).exists() for name in ('scores.json','heads.npz','verified.json'))
    assert digest(SPEC)==setup['spec_sha256'] and digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    for k,h in setup['code'].items():
        assert digest(HERE/(k+'.py'))==h
    path=out/'blocked.npz'
    assert digest(path)==setup['blocked']['sha']
    with np.load(path) as f:
        v=dict(f)
    expected=v.pop('expected')
    assert {k:fingerprint(x) for k,x in v.items()}==setup['checks']['stamp']
    projected(root,'Paired',dict(Message=v['raw'],Key=v['key']))
    f=root/'exp_00368/001_attachments'
    prior=load(f/'verified.json')
    assert setup['f368']==digest(f/'verified.json') and digest(f/'inputs.npz')==prior['raw']['inputs']
    with np.load(f/'inputs.npz') as z:
        original=z['ids'].reshape(-1,2,8)
    eq(original.reshape(-1,8),expected[:512])
    assert digest(f/'Paired.npz')==prior['raw']['Paired']
    with np.load(f/'Paired.npz') as z:
        table={bytes(name):key for name,key in zip(expected[:512],v['key'][:512])}
        eq([table[bytes(pair[:8])] for pair in z['ids'][512:]],z['keys'][512:])
    assert setup['checks']['local']==prior['views']['LocalKey']
    tok=Tokenizer.from_file(str(root/'exp_00257/001_corpus/tokenizer.json'))
    fresh=expected[512:2560].reshape(-1,2,8)
    for j,row in enumerate(fresh):
        eq(row[:,1:],original[j//64*16+j%8,:,1:])
        who=[tok.decode([int(k)]).strip() for k in row[:,0]]
        pair=NAMES[2*(j//8%8):2*(j//8%8)+2]
        assert who==(pair[::-1] if (j%4 in (1,2)) else pair)
    eq(np.roll(fresh,1,axis=2).reshape(-1,8),expected[2560:])
    failed=[]
    for i,(x,y) in enumerate(zip(expected,v['read'],strict=True)):
        if tuple(x)!=tuple(y):
            failed.append(i)
            print('Child',i,tok.decode(x.tolist()),'=>',tok.decode(y.tolist()))
    assert failed==setup['blocked']['rows'] and failed
    observed,=[r for r in setup['observations'] if r['group']=='exact']
    assert observed['value']==len(failed) and observed['count']==len(expected)==4608
    print('CPU confirmed setup failure, no fit. Failed reads',len(failed),
          'unique failed texts',len(set(map(bytes,expected[failed]))))


def audit(out,root):
    setup=load(out/'setup.json')
    if 'blocked' in setup:
        return blocked(setup,out,root)
    scores=load(out/'scores.json')
    assert scores==load(out/'verified.json') and scores['setup']==digest(out/'setup.json')
    assert digest(SPEC)==setup['spec_sha256'] and digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    assert setup['f368']==digest(root/'exp_00368/001_attachments/verified.json')
    for k,h in setup['code'].items():
        assert digest(HERE/(k+'.py'))==h
    raw={}
    for name,h in scores['raw'].items():
        path=out/(name+'.npz')
        assert digest(path)==h
        with np.load(path) as f:
            raw[name]=dict(f)
        assert all(np.isfinite(v).all() for v in raw[name].values())
    p,d,c,v,a=[raw[k] for k in ('panels','data','children','evaluation','heads')]
    for b,e in ((p,setup['panels']),(d,setup['data']),(v,setup['checks']['stamp'])):
        assert {k:fingerprint(x) for k,x in b.items()}==e
    sources(root,p,d,setup['counts'])
    eq(v['read'],np.vstack([p[k] for k in ('Original','Fresh','Shift')]).reshape(-1,8))
    projected(root,'Paired',dict(Message=v['raw'],Key=v['key']))
    fits(a,c,v,d,scores['pilot'])
    passes=[]
    for name,start,n in (('Original',0,256),('Fresh',256,1024),('Shift',1280,1024)):
        rows=np.arange(2*start,2*(start+n)).reshape(n,2)
        flip=p['shuffle'][start:start+n]==1
        rows[flip]=rows[flip,::-1]
        subject=p[name][:,:,int(name=='Shift')].copy()
        subject[flip]=subject[flip,::-1]
        addr={k:a[k][rows] for k in LEARNED}
        addr.update(First=v['read'][rows,0],Supplied=subject,Raw=v['packet'][rows])
        views=scores['views'][name]
        for k,x in addr.items():
            recount(raw[name],k,views[k],v['key'][rows],x,subject)
        if name!='Shift':
            assert views['First']==views['Supplied']
            h=views['Matched']
            lead=h['rate']-max(views[k]['rate'] for k in ('Displaced','Initial'))
            gates=dict(total=h['rate']>=.75,actor=h['actor']>=.9,order=min(h['orders'])>=.7,lead=lead>=.1)
            passes.append(all(gates.values()))
            assert scores['result']['panels'][name]==dict(gates=gates,gap=lead,passed=passes[-1])
        else:
            assert views['First']['actor']==.5
        print('Recounted',name,n*2,'decisions,',len(addr),'methods')
    assert scores['result']['decision']==scores['decision']==('success' if all(passes) else 'negative')
    print('F372 CPU checks passed')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
