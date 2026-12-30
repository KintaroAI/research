"""F411. Verify the indirect F373 checksum through both parents, then recount the trials."""
from pathlib import Path
import sys

import numpy as np
from audit257 import digest,load
from audit359 import solve,verify_interval
from audit411 import check

eq=np.testing.assert_array_equal
ARCHIVES=('old','middle','new')
TASKS=('ShortContiguous','LongContiguous','ShortGap','LongGap')


def validated(directory,expected):
    result=load(directory/'verified.json')
    assert digest(directory/'verified.json')==expected
    assert result==load(directory/'scores.json') and result['setup']==digest(directory/'setup.json')
    return load(directory/'setup.json'),result


def dependencies(cfg,root):
    stable=root/'exp_00396/001_stableforecast'
    previous=root/'exp_00403/001_generations'
    panel=root/'exp_00373/001_scales'
    one,r1=validated(stable,cfg['f396'])
    two,r2=validated(previous,cfg['f403'])
    assert two['f396']==cfg['f396'] and one['f373']==two['f373']
    assert cfg['f257']==one['f257']==two['f257']
    _,r0=validated(panel,one['f373'])
    return (stable,r1),(previous,r2),(panel,r0)


def records(pair,key):
    folder,r=pair
    src=folder/(key+'.npz')
    assert digest(src)==r['raw'][key]
    with np.load(src,allow_pickle=False) as z:return dict(z)


def losses(out,log):
    assert digest(out/'Pair.pt')==log['weights'] and digest(out/'Pair.npy')==log['log']
    x=np.load(out/'Pair.npy',allow_pickle=False).T
    assert x.shape==(17,log['steps']) and np.isfinite(x).all() and (x[16]>0).all()
    copy=x[11:15].mean(0)+x[15]/2
    short=x[5]*.1+x[6]+x[7]
    long=x[8]*.1+x[9]+x[10]
    for col,value in [(2,copy),(3,short),(4,long),(0,copy+(short+long)/2+x[16]/4)]:
        np.testing.assert_allclose(x[col],value,atol=1e-5,rtol=1e-6)


def main(out,root):
    cfg,r=validated(out,digest(out/'scores.json'))
    for k,h in cfg['code'].items():assert digest(Path(__file__).with_name(k+'.py'))==h
    stable,prev,panel=dependencies(cfg,root)
    base=records(stable,'Practice')
    data=records((out,r),'Pair')
    controls={arm:records(prev,arm) for arm in ('Latest','First')}
    y=base['ids']
    assert y.shape==(2048,64)
    for group in (data,*controls.values()):
        eq(group['ids'],y)
        eq(group['oldwire'],base['oldwire'])
        eq(group['middlewire'],base['wire'])
    training=r['training']['Pair']
    losses(out,training)
    result=r['results']['Pair']
    changes=[]
    scores={}
    for k in ARCHIVES:
        before=(base['old' if k=='old' else 'new']==y).all(1)
        right=data[k]==y
        hit=right.all(1)
        scores[k]=hit.mean()
        row=result['read'][k]
        assert right.mean()==row['token'] and hit.sum()==row['exact']
        assert (hit&~before).sum()==row['repaired'] and (before&~hit).sum()==row['lost']
        check(hit.astype(int)-before,row['delta'])
        if k!='new':changes.append(row['delta'])
        for name,group in controls.items():
            check(hit.astype(int)-(group[k]==y).all(1),r['diff'][name][k])
    for k in TASKS:
        perm=records(panel,'Both-'+k)['perm']
        hit=solve(data[k],perm)[1]
        scores[k]=hit.mean()
        assert hit.sum()==result['order'][k]
        verify_interval(hit.astype(float)-solve(base[k],perm)[1],result['delta'][k])
        if k in TASKS[:2]:changes.append(result['delta'][k])
        for name,group in controls.items():
            verify_interval(hit.astype(float)-solve(group[k],perm)[1],r['diff'][name][k])
    ok=training['steps']==12288 and all(scores[k]>=.85 for k in ARCHIVES)
    ok=ok and scores[TASKS[0]]>=.45 and scores[TASKS[1]]>=.40
    ok=ok and min(v['mean'] for v in changes)>=-.05
    precise=min(v['ci95'][0] for v in changes)>-.05
    assert result['status']==('negative' if not ok else 'success' if precise else 'inconclusive')
    other=r['diff']['Latest']
    ok=ok and other['old']['mean']>=.05 and other['middle']['mean']>=-.02
    precise=precise and other['old']['ci95'][0]>0 and other['middle']['ci95'][0]>-.02
    assert r['decision']==('negative' if not ok else 'success' if precise else 'inconclusive')
    print('Verified F373 through F396 and F403, all three archives, losses and ordering decisions',r['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
