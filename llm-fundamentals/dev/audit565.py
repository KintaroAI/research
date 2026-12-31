"""F565. Replay visited leaves, posting ranks, Found scores and timing rules on CPU."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

from audit257 import digest,load
from audit524 import archive,close
from audit545 import logits,unit
from audit555_search import tree,lexical,checkmix
import recsa_mixcost_data as data

eq=np.testing.assert_array_equal
ARMS=['Recent','Tree','Even','Lex','RareKeys','Mix','Wide','NumPyEven','NumPyMix','Exact']
STAGES=['encode','tree','lex','merge','rank','read','total']


def selection(bank,raw,params,deviation,meta,build,flags):
    ref=bank['reference']
    z=dict(nodes=ref['nodes'],order=ref['order'],visited=raw['Tree_visited'],
           work=raw['Lex_work'],full=raw['RareKeys_work'],ledger=ref['ledger'])
    for arm in ('Tree','Even','Lex','RareKeys','Mix','Wide','Exact'):
        z[arm]=raw[arm+'_ids']
    route=dict(key=bank['key'],v=bank['v'],visited=raw['Even_visited'])
    tree(route,z,meta)
    lexical(bank['x'],bank['q'],flags,z,meta)
    checkmix(z['Tree'],z['Lex'],z['Mix'])
    checkmix(z['Even'],z['RareKeys'],z['Wide'])
    eq(z['Exact'],z['Mix'])
    for arm in ARMS[1:]:
        base=arm.replace('NumPy','')
        ids=raw[arm+'_ids']
        eq(ids,ref[base+'_ids'])
        full=base in ('Even','RareKeys','Wide')
        if base not in ('Lex','RareKeys'):
            prefix='Even' if full else 'Tree'
            eq(raw[arm+'_top'],z[prefix])
            eq(raw[arm+'_visited'],raw[prefix+'_visited'])
            count=(1150,192) if full else (584,87)
            eq(raw[arm+'_beam'],np.tile(count,(3072,1)))
        if base not in ('Even','Tree'):
            eq(raw[arm+'_literal'],z['RareKeys' if full else 'Lex'])
            eq(raw[arm+'_work'],z['full' if full else 'work'])
        if base=='Exact':
            score=(unit(bank['key'][ids])*unit(bank['v'])[:,None]).sum(-1)
            close(score,raw[arm+'_sim'])
        else:
            x=raw[arm+'_features']
            eq(x,ref[base+'_features'])
            model,mean,sd=params
            score=logits((x-mean)/sd,model)
            close(score,raw[arm+'_scores'])
            close(score,ref[base+'_values'])
        choice=np.lexsort((np.broadcast_to(np.arange(16),score.shape),-score))[:,:2]
        eq(raw[arm+'_choice'],np.take_along_axis(ids,choice,axis=1))
        eq(raw[arm+'_choice'],ref[base+'_choice'])
    for arm in ARMS:
        expected=ref['cost'][arm.replace('NumPy','')]
        measured=raw[arm+'_cost']
        close(expected,measured)
        assert float(np.max(np.abs(expected-measured)))==deviation[arm]
    assert build['tree']==meta['tree']
    assert all(build[k]>0 for k in ('key_time','tree_time','lex_time'))
    post=build['lex']
    assert post['keys']==meta['lex']['events'] and post['links']==meta['lex']['links']
    assert post['weights']==49153*16 and post['table']==2**23 and post['post']==2**24
    assert post['storage']==sum(post[k] for k in ('obj','table','post','weights','flags','wrapper'))


def audit_time(timing,anchors,report):
    assert timing['uuid'].startswith('GPU-') and len(timing['rounds'])==10
    timings={a:[] for a in ARMS}
    for j,run in enumerate(timing['rounds']):
        assert run['order']==ARMS[j:]+ARMS[:j] and set(run['data'])==set(ARMS)
        for arm in ARMS:
            name=arm.replace('NumPy','')
            times=[]
            for entry,(ix,raw,bank) in zip(run['data'][arm],anchors,strict=True):
                delta=[entry[k] for k in STAGES]
                assert min(delta)>=0 and entry['read']>0
                assert (entry['encode']==0)==(name=='Recent')==(entry['rank']==0)
                assert (entry['tree']==0)==(name in ('RareKeys','Lex','Recent'))
                assert (entry['lex']==0)==(name in ('Tree','Even','Recent'))
                assert (entry['merge']>0)==(name in ('Wide','Mix','Exact'))
                close(sum(delta[:-1]),delta[-1])
                times.append(delta)
                baseline=raw[arm+'_cost'][ix]
                actual=baseline.copy()
                actual.ravel()[entry['changed']]=entry['values']
                eq(entry['changed'],np.flatnonzero(actual!=baseline))
                assert sha256(np.ascontiguousarray(actual)).hexdigest()==entry['forecast']
                close(actual,baseline)
                close(actual,bank['reference']['cost'][name][ix])
            timings[arm].append(np.add(*times))
    z={k:np.array(v) for k,v in timings.items()}
    for arm,rows in z.items():
        result=report['results'][arm]
        for i,k in enumerate(STAGES):
            close(result['stages'][k],[min(rows[:,i]),np.median(rows[:,i]),max(rows[:,i])])
        for k,base in z.items():
            close(result['ratio'][k],np.quantile(rows[:,-1]/base[:,-1],.5))
    ratios={k:np.median(z['Mix'][:,-1]/v[:,-1]) for k,v in z.items()}
    success=max(ratios['Even'],ratios['RareKeys'])<=1.25 and ratios['Wide']<=.95
    assert report['decision']==('success' if success else 'negative')
    assert report['optimized']==('success' if ratios['NumPyMix']<=.95 else 'negative')


def main(out,root):
    torch.set_num_threads(1)
    cfg,paths=data.bind(root)
    setup=load(out/'setup.json')
    r=load(out/'verified.json')
    assert all(setup[k]==v for k,v in cfg.items())
    assert all(v['value']==0 for v in setup['observations'])
    assert r==load(out/'scores.json') and digest(out/'setup.json')==r['setup']
    assert digest(out/'timings.json')==r['time_sha']
    timing=load(out/'timings.json')
    flags=torch.load(paths[370]/'Random-4096.pt',map_location='cpu',weights_only=True)['letters'].numpy()
    state,mean,sd=data.prior.weights(paths)
    params={k:v.double().numpy() for k,v in state.items()},mean,sd
    banks=data.banks(paths,data.prior.old.panel(paths,'542'))
    rng=np.random.default_rng(5501)
    anchors=[]
    work=load(paths[555]/'verified.json')['work']
    for b,bank in enumerate(banks):
        raw=archive(out,r,str(b))
        ix=rng.choice(3072,64,replace=False)
        eq(bank['sample'],ix)
        selection(bank,raw,params,r['deviation'][str(b)],work['banks'][b],timing['build'][b],flags)
        anchors.append((ix,raw,bank))
        print('CPU verified tree, postings, shortlist, choices and forecast costs for bank',b,flush=True)
    audit_time(timing,anchors,r)
    print('CPU verified all timings and decisions.')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
