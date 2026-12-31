"""F575. Recover lookup eligibility and all three nested mixture prices on CPU."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from audit569 import near,eq
from audit574 import joint,posterior,TRIPLE,TAPES

NAMES=('Original','Four','Two','Positive','Tail','Pace','Never')


def calls(f):
    short=(f['Local512']-f['Local']).reshape(-1,16,32)
    advantage=short.sum(2)
    earlier=np.stack([advantage[:,:j].sum(1) for j in range(16)],1)
    recent=np.stack([advantage[:,max(0,j-2):j].sum(1) for j in range(16)],1)
    lead=(f['V96']-f['V512']).sum(1)
    history=(f['Local96']-f['Local512']).reshape(-1,4,32).sum(2)
    original=(np.c_[lead,history[:,:3]].cumsum(1)<4).reshape(-1,16)
    eq(original,f['History_calls'].reshape(-1,16))
    return [original,original&(earlier>=4),original&(earlier>=2),original&(earlier>0),
            original&(recent>=4),original&np.tile([True,False,False,False],4),original&False]


def verify(out,root,tag,doc):
    path=out/(tag+'.npz')
    assert digest(path)==doc['files'][tag]
    r=dict(np.load(path))
    tr=tag in TRIPLE
    f=np.load(root/('exp_00564/001_phase' if tr else 'exp_00567/001_tape')/(tag+'.npz'))
    e=np.load(root/('exp_00572/001_vspans' if tr else 'exp_00569/001_echo')/(tag+'.npz'))
    z=np.load(root/'exp_00574/001_warrant'/(tag+'.npz'))
    full=e['Full' if tr else 'LongEvents'].reshape(-1,512,8)
    end=f['end']
    def cut(y):
        return np.stack([row[j-128:j] for row,j in zip(y,end)]) if tr else y
    anchor=z['Anchor']
    short=f['Local']
    earlier=joint(f['Local96'],f['Tree'],.5,32)[0]
    v=dict(Anchor=cut(anchor).mean(1))
    for k,yes in zip(NAMES,calls(f)):
        eq(yes,r[k+'Calls'])
        offer=np.where(yes.reshape(-1,4).repeat(32,axis=1),earlier,short)
        forecast=joint(short,offer,.125,128)[0].reshape(-1,512)
        cost=joint(anchor,posterior(forecast,full),.05,512)[0]
        if k=='Original':
            near(cost,z['Guard'])
        if k=='Never':
            near(cost,z['GuardCopy'])
        if k=='Four':
            near(cost,r[k])
        v[k]=cut(cost).mean(1)
        v[k+'Calls']=yes.sum(1)
        t=doc['table'][tag][k]
        near(v[k],r['mean'+k])
        eq(v[k+'Calls'],r['mean'+k+'Calls'])
        eq([yes.size,yes.sum(),126*yes.sum()],[t['blocks'],t['calls'],t['comparisons']])
        diff=cut(cost-anchor)
        near([v[k].mean(),diff.max(),diff.sum(1).max(),cut(yes.repeat(32,1)).mean()],
             [t['cost'],t['peak'],t['worst'],t['coverage']])
    print('F575 checked schedules, budgets and costs',tag,flush=True)
    return {key:r['mean'+key] for key in v}


def grade(rows):
    point,lower,_=np.min(rows,axis=0)
    return 'negative' if point<0 else 'success' if lower>=0 else 'inconclusive'


def audit(out,root):
    doc=load(out/'verified.json')
    assert doc==load(out/'scores.json') and doc['setup']==digest(out/'setup.json')
    data={t:verify(out,root,t,doc) for t in TRIPLE+TAPES}
    a,b,c=[data[t] for t in TRIPLE]
    idx=np.random.default_rng(5751).integers(2048,size=(5000,2048),dtype='i4')
    for k in NAMES:
        case=doc['cases'][k]
        ci=case['ci']
        ga=a['Never']-a[k]
        gb=b['Never']-b[k]
        ma=ga-.8*(a['Never']-a['Original'])
        mb=gb-.8*(b['Never']-b['Original'])
        d=dict(gain=ga,specific=ga-gb,margin=ma,net=ma-mb,pace=a['Pace']-a[k],
               intact=c['Anchor']-c[k],removed=b['Anchor']-b[k],over=a['Anchor']-a[k])
        for key,y in d.items():
            near(ci[key],[y.mean(),*np.quantile(y[idx].mean(1),[.025,.975])],1.e-10)
        checks=[ci['margin'],ci['net'],np.array(ci['intact'])+.002,np.array(ci['removed'])+.002]
        for i,t in enumerate(TAPES):
            z=data[t]
            n=len(z[k])
            choice=np.random.default_rng(5671+i).integers(n,size=(5000,n//64),dtype='i4')
            checks.append(np.array(ci[t]['gain'])+.00015)
            stats=dict(gain=z['Anchor']-z[k],pace=z['Pace']-z[k],passage=z['Never']-z[k],
                       calls=z['OriginalCalls']/4-z[k+'Calls'])
            for key,y in stats.items():
                blocks=np.stack([np.roll(y,-j) for j in range(64)]).mean(0)
                q=np.quantile(blocks[choice].mean(1),[.025,.975])
                near(ci[t][key],[y.mean(),*q],1.e-10)
        checks.append(ci['Stories']['calls'])
        assert case['decision']==grade(checks)
        assert case['strict']==grade(checks+[ci['Plays']['calls']])
    print('F575 independent replay passed all intervals and decisions')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:3]))
