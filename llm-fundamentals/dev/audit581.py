"""F581. Rebuild every suffix decision and all prices using joint probabilities."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from audit569 import near,eq
from audit574 import joint,posterior,TRIPLE
from audit575 import calls


def policies(f):
    original,four=calls(f)[:2]
    losses=f['Local512'].reshape(-1,512)
    price=f['Local96'].reshape(-1,512)
    votes=f['FullVotes']
    steps=[]
    signals=[]
    for j in range(16):
        if j:
            pos=slice((j-1)*32,j*32)
            v=losses[:,pos]
            e=votes[:,pos]
            signals.append(np.any((v>=8)&(e[:,:,2]>0)&(e[:,:,1]==e[:,:,5]),axis=1))
            steps.append(v-price[:,pos])
        else:
            signals.append(np.zeros(len(losses),bool))
            steps.append(f['V512'][::4]-f['V96'][::4])
    block=np.stack(steps,axis=1)
    best=np.max([block[:,:,i:].sum(2) for i in range(32)],axis=0)
    good=np.stack(signals,1)
    triggers=dict(Suffix=best>=4,Lower=best>=2,HalfBit=best>=.5,FullBlock=block.sum(2)>=4,
                  Match=good,Either=good|(best>=4))
    return {k:original&(four|mask) for k,mask in triggers.items()}


def verify(tag,out,root,doc):
    path=out/(tag+'.npz')
    assert digest(path)==doc['files'][tag]
    r=dict(np.load(path))
    f=dict(np.load(root/'exp_00579/001_permute'/(tag+'.npz')))
    phase=f['phase']
    def cut(x):
        return np.stack([row[p:p+128] for row,p in zip(x,phase)])
    rows=dict(Anchor=cut(f['Anchor']).mean(1))
    left=np.clip(f['address']//8*8-60,0,15616)
    delta=32*np.arange(16)-phase[:,None]
    origin=(11649+phase)[:,None]
    valid=(delta>=0)&(delta<128)&(left<origin+128)&(left+128>origin)
    local=f['Local']
    view=joint(f['Local96'],f['Tree'],.5,32)[0]
    sched=policies(f)
    for k in ('Never','Four','Original'):
        sched[k]=f[k+'Calls']
    for k,yes in sched.items():
        eq(yes,r[k+'Calls'])
        if k in f:
            cost=f[k]
        else:
            proposed=np.where(yes.reshape(-1,4).repeat(32,1),view,local)
            y=joint(local,proposed,.125,128)[0].reshape(-1,512)
            w=posterior(y,f['FullVotes'])
            cost=joint(f['Anchor'],w,.05,512)[0]
        near(cut(cost).mean(1),r['mean'+k])
        rows[k]=r['mean'+k]
        rows[k+'Calls']=yes.sum(1)
        if k=='Suffix':
            near(cost,r[k])
        v=doc['table'][tag][k]
        assert (yes.sum(),yes.size)==(v['calls'],v['total'])
        if tag=='Interrupted':
            assert np.any(valid&yes,axis=1).sum()==v['contact']
        assert (rows[k]-rows['Anchor']>1.e-10/128).sum()==v['harm']
        near([rows[k].mean(),cut(yes.repeat(32,axis=1)).mean()],[v['cost'],v['coverage']])
        near([x.mean() for x in np.split(cut(f['Never']-cost),4,axis=1)],v['by32'])
    print('F581 checked retrieval and probabilities',tag,flush=True)
    return rows


def main(out,root):
    doc=load(out/'verified.json')
    assert doc==load(out/'scores.json') and doc['setup']==digest(out/'setup.json')
    a,b,c=[verify(t,out,root,doc) for t in TRIPLE]
    idx=np.random.default_rng(5792).integers(1536,size=(5000,24),dtype='i4')
    def net(k):
        return a['Never']-a[k]-(b['Never']-b[k])
    for k,case in doc['cases'].items():
        ci=case['ci']
        d=dict(gain=a['Never']-a[k],specific=net(k),reference=net('Original'),
               extra=net(k)-net('Four'),margin=net(k)-.8*net('Original'),
               budget=c['OriginalCalls']/4-c[k+'Calls'],intact=c['Anchor']-c[k])
        for key,v in d.items():
            blocks=np.stack([np.roll(v,-j) for j in range(64)]).mean(0)
            near(ci[key],[v.mean(),*np.quantile(blocks[idx].mean(1),[.025,.975])],1.e-10)
        if k in ('Original','Never','Four'):
            continue
        margins=np.min([ci['margin'],ci['budget'],np.array(ci['intact'])+.002],0)
        extra=np.minimum(ci['extra'],ci['reference'])
        basic=np.minimum(ci['gain'],ci['specific'])
        point=margins[0]>=0 and basic[0]>=.005 and extra[0]>0
        sure=margins[1]>=0 and basic[1]>0 and extra[1]>0
        assert case['decision']==('negative' if not point else 'success' if sure else 'inconclusive')
    print('F581 paired intervals and decisions passed')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:3]))
