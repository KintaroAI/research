"""F563. Reconstruct decisions from visible cumulative odds and saved prices."""
from pathlib import Path
import sys
import hashlib
import numpy as np
from audit558 import eq,near,combine,load,digest

GROUPS=('Interrupted','Removed','Intact')


def controls(out,root):
    old=root/'exp_00558/001_protected'
    ref=load(old/'verified.json')
    now=load(out/'verified.json')
    assert now==load(out/'scores.json') and digest(out/'setup.json')==now['setup']
    panel=dict(np.load(old/'panel.npz'))
    rows={}
    prices={}
    first=[]
    previous=[]
    for tag in GROUPS:
        assert digest(out/(tag+'.npz'))==now['files'][tag]
        f=prices[tag]=dict(np.load(old/(tag+'.npz')))
        r=rows[tag]=dict(np.load(out/(tag+'.npz')))
        def cost(n):
            x=panel[tag][128:,16257-n:16257]
            assert hashlib.sha256(x.tobytes()).hexdigest()==str(r[str(n)+'_input'])
            t=r[str(n)]
            return ((t[:,:,1]-t[:,:,0])/np.log(2.)).sum(1)
        first.extend(cost(96)-cost(512))
        previous.extend((f['Local96']-f['Local512']).reshape(2048,4,32).sum(2))
    prev=np.array(previous)
    initial=np.array(first)
    decisions={k:np.empty((6144,4),bool) for k in ('History','Blind','Latest','Equal','Always')}
    for j in range(4):
        current=prev[:,:j].sum(1)
        decisions['Always'][:,j]=True
        decisions['History'][:,j]=initial+current<4
        decisions['Blind'][:,j]=current<4
        decisions['Equal'][:,j]=initial+current<0
        decisions['Latest'][:,j]=(prev[:,j-1] if j else initial)<4
    for src,dst in [('History','Rotated'),('Blind','RotatedBlind')]:
        d=decisions[src]
        decisions[dst]=d[(np.arange(6144)-1024)%6144]
    summary={}
    for g,tag in enumerate(GROUPS):
        r=rows[tag]
        f=prices[tag]
        local=combine(f['Local512'],combine(f['Local96'],f['Local32']),.25,128)
        read=combine(f['Local96'],f['Tree'])
        near(local,r['Local'])
        near(f['Local512'],r['Local512'])
        x=summary[tag]=dict(Local=local.mean(1),Local512=f['Local512'].mean(1))
        for k,c in decisions.items():
            call=c[g*2048:g*2048+2048]
            eq(r[k+'_calls'],call)
            second=np.where(call.repeat(32,axis=1),read,local)
            issued=combine(local,second,.125,128)
            near(r[k],issued)
            assert (issued-r['Local512']).mean(1).max()<.005
            item=now['table'][tag][k]
            assert int(call.sum())==item['count']
            eq(call.sum(0),item['by_block'])
            near([issued.mean(),(local-issued).mean()],[item['mean'],item['saving']])
            assert ((local-issued).sum(1)<-1.e-9).sum()==item['harmed']
            x[k]=issued.mean(1)
        near(x['Always'].mean(),ref['summary'][tag]['cost']['Protected'])
    x,y,z=[summary[k] for k in GROUPS]
    rng=np.random.default_rng(5631)
    idx=rng.integers(1024,size=(5000,1024),dtype='i4')
    for name,rotated in [('Blind','RotatedBlind'),('History','Rotated')]:
        expected=now['cases'][name]
        def gain(arm):
            return .15*arm['Local']+.85*arm['Always']-arm[name]
        off=~decisions[name].reshape(3,2048,4)
        cases=dict(retain=gain(x),specific=gain(x)-gain(y),intactskips=off[2].mean(1),
                   allskips=off.mean((0,2)),intact=z['Local512']-z[name],
                   removed=y['Local512']-y[name],rotation=x[rotated]-x[name])
        tests=dict(retain=0,specific=0,intactskips=.5,allskips=.2,rotation=.003,intact=-.005,removed=-.005)
        point=sure=True
        for k,v in cases.items():
            means=(v[idx]+v[idx+1024]).mean(1)/2
            low,high=np.percentile(means,[2.5,97.5])
            near(expected['ci'][k],[v.mean(),low,high])
            point &= v.mean()>=tests[k]
            sure &= low>0 if k=='rotation' else low>=tests[k]
        assert expected['decision']==('negative' if not point else 'success' if sure else 'inconclusive')
    print('F563 CPU verified visible odds, calls, costs, paired bootstrap and both decisions')


if __name__=='__main__':
    assert __debug__
    controls(*map(Path,sys.argv[1:3]))
