"""F565. Timing each stage of two searches, one selection and the Shared forecast."""
import os
from time import perf_counter,sleep,time

import numpy as np
import torch

import recsa_blendlist_index as search
from recsa_stream_bench import gpu
import recsa_stream_read as read
import recsa_sharedprice_read as reader
import recsa_liverank_select as select
from recsa_mixcost_index import SIZES
from subword_common import fingerprint

ARMS=('Recent','Tree','Even','Lex','RareKeys','Mix','Wide','NumPyEven','NumPyMix','Exact')
STAGES=('encode','tree','lex','merge','rank','read','total')
BUDGETS={'Recent':(0,0),'Tree':(29,0),'Even':(64,0),'Lex':(0,8),'RareKeys':(0,16),
         'Mix':(29,8),'Wide':(64,16),'Exact':(29,8)}
eq=np.testing.assert_array_equal


def execute(models,ranker,query,target,tree,posting,arm,measure=False):
    # The only inputs are the current words, targets for the causal reader,
    # both indexes and frozen models. No archived proposal or target label
    # can enter the retrieval or selection functions.
    base=arm.removeprefix('NumPy')
    breadth,cap=BUDGETS[base]
    writer=models[1]
    key=tree.reference.key
    records=tree.reference.text
    result={}
    if measure:
        torch.cuda.synchronize()
    t0=perf_counter()
    if base=='Recent':
        t1=t2=t3=t4=t5=t0
        selected=similarity=None
    else:
        v=result['v']=read.encode(writer,query)
        if measure:
            torch.cuda.synchronize()
        t1=perf_counter()
        if breadth:
            ids,result['visited'],result['beam']=tree.query(v,breadth,arm!=base)
            result['top']=ids
            t2=perf_counter()
        else:
            t2=t1
        if cap:
            literal,result['work']=posting.query(query,cap)
            result['literal']=literal
            t3=perf_counter()
        else:
            t3=t2
        if cap and breadth:
            ids=search.alternate(ids,literal)
            t4=perf_counter()
        else:
            ids=ids if breadth else literal
            t4=t3
        result['ids']=ids
        rank='Exact' if base=='Exact' else 'Recomputed'
        choice=select.select(rank,records,query,key,v,ids,writer,ranker)
        for k in ('features','scores','sim','choice'):
            if k in choice:
                result[k]=choice[k]
        selected,similarity=choice['records'],choice['cos']
        if measure:
            torch.cuda.synchronize()
        t5=perf_counter()
    mode='Recent' if base=='Recent' else 'Shared'
    result['cost']=reader.run(models,mode,query,target,selected,similarity,count=not measure)['cost']
    if measure:
        torch.cuda.synchronize()
    t6=perf_counter()
    return result,dict(zip(STAGES,[t1-t0,t2-t1,t3-t2,t4-t3,t5-t4,t6-t5,t6-t0],strict=True))


def compare(result,bank,arm,ix):
    base=arm.removeprefix('NumPy')
    ref=bank['reference']
    width,cap=BUDGETS[base]
    if width:
        eq(result['top'],ref['Tree_ids' if width==29 else 'Even_ids'][ix])
        eq(result['visited'],ref['visited' if width==29 else 'full_visited'][ix])
        eq(result['beam'],np.tile(np.asarray(SIZES[width]),(len(result['top']),1)))
    if cap:
        eq(result['literal'],ref['Lex_ids' if cap==8 else 'RareKeys_ids'][ix])
        eq(result['work'],ref['work' if cap==8 else 'full_work'][ix])
    if base!='Recent':
        eq(result['v'],bank['v'][ix])
        eq(result['ids'],ref[base+'_ids'][ix])
        eq(result['choice'],ref[base+'_choice'][ix])
        if base=='Exact':
            np.testing.assert_allclose(result['sim'],ref['cosine'][ix],atol=1.e-12,rtol=0)
        else:
            eq(result['features'],ref[base+'_features'][ix])
            np.testing.assert_allclose(result['scores'],ref[base+'_values'][ix],atol=2.e-11,rtol=0)
    expected=ref['cost'][base][ix]
    np.testing.assert_allclose(result['cost'],expected,rtol=0,atol=2.e-11)
    return float(np.max(np.abs(result['cost']-expected)))


def measure(models,ranker,banks,stores):
    delay=max(0.,float(os.getenv('F565_EARLIEST_TIMER','0'))-time())
    print('Full outputs matched. Timing delay in seconds',round(delay,2),flush=True)
    if delay:
        sleep(delay)
    log=dict(uuid=gpu(),rounds=[])
    for j in range(-1,len(ARMS)):
        i=max(j,0)
        order=ARMS[i:]+ARMS[:i]
        trials={}
        assert gpu()==log['uuid']
        for arm in order:
            calls=trials[arm]=[]
            for bank,(tree,posting,expected) in zip(banks,stores,strict=True):
                ix=bank['sample']
                z,costs=execute(models,ranker,bank['q'][ix],bank['y'][ix],tree,posting,arm,True)
                compare(z,bank,arm,ix)
                target=expected[arm][ix]
                np.testing.assert_allclose(z['cost'],target,atol=2.e-11,rtol=0)
                changed=np.flatnonzero(z['cost']!=target)
                costs.update(forecast=fingerprint(z['cost']),changed=changed.tolist(),
                             values=z['cost'].ravel()[changed].tolist())
                calls.append(costs)
        assert gpu()==log['uuid']
        if j>=0:
            log['rounds'].append(dict(order=list(order),data=trials))
        print('Timed all ten paths in round',j,flush=True)
    return log


def summarize(log):
    data={}
    for arm in ARMS:
        data[arm]=np.array([sum((np.array([a[k] for k in STAGES])
                    for a in t['data'][arm])) for t in log['rounds']])
        assert data[arm].shape==(10,7)
    summary={}
    for arm,x in data.items():
        stages={k:np.percentile(x[:,i],[0,50,100]).tolist() for i,k in enumerate(STAGES)}
        summary[arm]=dict(stages=stages,ratio={k:float(np.median(x[:,-1]/v[:,-1])) for k,v in data.items()})
    return summary


def verdict(summary):
    rows=summary['Mix']['ratio']
    ok=rows['RareKeys']<=1.25 and rows['Even']<=1.25 and rows['Wide']<=.95
    return dict(decision='success' if ok else 'negative',
                optimized='success' if rows['NumPyMix']<=.95 else 'negative')
