"""F111. Separate the effect of training one copy from the effect of keeping its parent."""
from pathlib import Path
import json
import sys
import numpy as np
from absence_score import RANGES, OLD, MARGIN, P, allowed
from one_learner import PROBES, ENDS, ARMS, select


def contest(old, moving, copy, mask, child):
    """Col 4 is the single new child. Col 5 is its alternative F109 trajectory."""
    n = len(mask)
    assert old.shape == moving.shape == (n,128,4)
    assert copy.shape == (n,128)
    stack = np.concatenate((old,copy[...,None],moving[:,:,[child]],moving),axis=2)
    assert np.isfinite(stack).all() and np.min(stack)>=0
    pre = stack[:,:P].sum(1,dtype=np.float64)
    suffix = stack[:,P:].mean(1,dtype=np.float64)/np.log(2)
    empty = np.zeros(pre.shape,bool)
    original = empty.copy()
    original[:,:4] = mask
    current = empty.copy()
    current[:,6:] = mask
    added, retro = original.copy(), original.copy()
    added[:,4] = retro[:,5] = True
    replace = added.copy()
    replace[:,child] = False
    alone = empty.copy()
    alone[:,4] = True
    methods = dict(Original=original,Current=current,Retrospective=retro,Alone=alone,
                   Replace=replace,Add=added)
    out = {}
    for name,eligible in methods.items():
        assert eligible.any(1).all()
        who = np.where(eligible,pre,np.inf).argmin(1)
        loss = suffix[np.arange(n),who]
        out[name]=(who,loss,eligible.sum(1))
    return out


def summarize(result,child):
    # Versions of the same child share a lineage when counting switches.
    lineage = np.array([0,1,2,3,child,child,0,1,2,3])
    first,ref,_ = result['Original']
    current = result['Current'][1]
    summary = {}
    for name,(who,loss,calls) in result.items():
        group = {}
        for k,s in RANGES.items():
            d = loss[s]-ref[s]
            group[k] = dict(bpc=float(loss[s].mean()), delta=float(d.mean()),
                          vs_current=float((loss[s]-current[s]).mean()),
                          helped=int((d<0).sum()), hurt=int((d>0).sum()),
                          changed=int((lineage[who[s]]!=first[s]).sum()), copy=int(np.isin(who[s],[4,5]).sum()),
                          candidates=float(calls[s].mean()))
        worst = max(OLD,key=lambda k:group[k]['delta'])
        checks = dict(acquire=group['H']['delta']<=-MARGIN,retain=group[worst]['delta']<=MARGIN,
                      near_current=group['H']['vs_current']<=MARGIN)
        summary[name] = dict(groups=group,worst=worst,checks=checks,
                             prefixes=int(calls.sum()),passed=all(checks.values()))
    return summary


def score(base,out,order):
    src,folder=base/order,out/order
    get=lambda p:json.loads(p.read_text())
    with np.load(src/'table.npz') as z:
        table=z['test']
    with np.load(src/'00064/Table.npz') as z:
        first=select(z['winner'])
        pre=z['loss'][:,P:].sum(dtype=np.float64)
        first_calls=int(np.isfinite(z['prefix'][:,:,0]).sum())
    cutoff=get(src/'00000/state.json')['provenance']['cutoff']
    reference=get(base/'summary.json')[order]['points']
    eligible={k:allowed(table,cutoff,k) for k in ('Table','Free')}
    old=np.load(src/'00000/Table-test.npy')
    online=dict.fromkeys(ARMS,pre)
    seconds=dict.fromkeys(ARMS,0.)
    answers={}
    checkpoints={}
    prev=64
    for n in ENDS:
        path=folder/f'{n:05}'
        info=get(path/'state.json')
        assert info['end']==n and info['provenance']['chosen']==first
        if n>64:
            for a in ARMS:
                losses=np.load(path/(a+'.npy'))
                assert losses.shape==(n-prev,128) and np.isfinite(losses).all()
                online[a]+=losses[:,P:].sum(dtype=np.float64)
                seconds[a]+=info['arms'][a]['seconds']
        prev=n
        if n not in PROBES:
            continue
        moving=np.load(src/f'{n:05}/Table-test.npy')
        ref=reference[str(n)]['stream']['Table']
        state=checkpoints[str(n)]={}
        for a,j in first.items():
            copy=np.load(path/(a+'-test.npy'))
            stream=float(online[a]/(96*n*np.log(2)))
            report=state[a]=dict(online=stream,vs_current=stream-ref['bpc'],seconds=seconds[a],
                                 forward_targets=128*n+P*first_calls,tests={})
            for rules,mask in eligible.items():
                raw=contest(old,moving,copy,mask,j)
                if n==64:
                    np.testing.assert_array_equal(raw['Add'][1],raw['Retrospective'][1])
                summary=summarize(raw,j)
                for k in RANGES:
                    control=reference[str(n)]['test']['Table'][rules][k]['bpc']
                    assert abs(summary['Current']['groups'][k]['bpc']-control)<1e-10
                for method,(who,bpc,_) in raw.items():
                    key=f'{rules}_{a}_{n}_{method}'
                    answers[key+'_who']=who.astype(np.uint8)
                    answers[key+'_loss']=bpc
                report['tests'][rules]=summary
            add=report['tests']['Table']['Add']
            report['online_pass']=report['vs_current']<=MARGIN
            report['overall']=add['passed'] and report['online_pass']
            row=add['groups']
            print(order,n,a,'online',round(stream,5),'Add changes',
                  *(round(row[k]['delta'],5) for k in RANGES),
                  'vs current H',round(row['H']['vs_current'],5),report['overall'])
    np.savez(folder/'answers.npz',**answers)
    early=checkpoints['1024']
    final=checkpoints['65536']
    h=lambda a: final[a]['tests']['Table']['Add']['groups']['H']['bpc']
    return dict(selected=first,first_prefixes=first_calls,points=checkpoints,
                early_gap=early['Most']['online']-early['Least']['online'],final_gap=h('Most')-h('Least'))


def decision(results):
    early=all(row['early_gap']<0 for row in results.values())
    return dict(early=early,lasting=early and all(row['final_gap']<=-MARGIN for row in results.values()),
                **{a:all(row['points']['65536'][a]['overall'] for row in results.values()) for a in ARMS})


if __name__=='__main__':
    base,out=map(Path,sys.argv[1:])
    results={o:score(base,out,o) for o in ('SG','GS')}
    results['decision']=decision(results)
    print(results['decision'])
    (out/'summary.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
