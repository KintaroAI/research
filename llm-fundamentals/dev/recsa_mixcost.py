"""F565. Hold the reader fixed and account for each search through the forecasts."""
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

import recsa_mixcost_data as data
import recsa_mixcost_index as index
import recsa_mixcost_timing as timing
import recsa_stream_read as read
from recsa_utility import save
from subword_common import digest,fingerprint,load,write,observations

eq=np.testing.assert_array_equal


def build(lib,writer,bank):
    x=bank['x']
    flags=writer.letters.cpu().numpy()
    torch.cuda.synchronize()
    t0=perf_counter()
    key=read.combine(read.encode(writer,x[:,64:]),read.encode(writer,x[:,:64]))
    torch.cuda.synchronize()
    t1=perf_counter()
    tree,ledger=index.make_tree(lib,x,key)
    t2=perf_counter()
    posting=index.make_lex(lib,tree.reference.text,flags)
    t3=perf_counter()
    ref=bank['reference']
    eq(key,bank['key'])
    eq(tree.reference.key,key)
    eq(tree.reference.text,x)
    eq(tree.reference.ids,ref['order'])
    eq(tree.nodes,ref['nodes'])
    eq(ledger,ref['ledger'])
    assert np.shares_memory(tree.reference.text,posting.text)
    assert all(np.shares_memory(z,tree.nodes) for z in tree.reference.layers)
    sizes=tree.reference.space()
    value=posting.space()
    assert value['rows']==49152 and sizes['keys']==sizes['text']==49152*256
    assert sizes['nodes']==tree.nodes.nbytes
    return tree,posting,dict(tree=sizes,lex=value,key_time=t1-t0,tree_time=t2-t1,lex_time=t3-t2)


def check_bank(lib,models,ranker,bank,preflight=False):
    tree,post,builds=build(lib,models[1],bank)
    ix=bank['sample'][:32] if preflight else slice(None)
    q,y=bank['q'][ix],bank['y'][ix]
    raw,costs,errors={},{},{}
    for arm in timing.ARMS:
        z,_=timing.execute(models,ranker,q,y,tree,post,arm)
        errors[arm]=timing.compare(z,bank,arm,ix)
        costs[arm]=z['cost']
        for k,v in z.items():
            if k!='v':
                raw[arm+'_'+k]=v
    for arm in ('Mix','Even'):
        for suffix in ('ids','top','visited','beam','features','scores','choice','cost'):
            eq(raw[arm+'_'+suffix],raw['NumPy'+arm+'_'+suffix])
    if preflight:
        broken=index.old.alternate(raw['Mix_top'],raw['Mix_literal'][::-1])
        assert not np.array_equal(broken,raw['Mix_ids'])
        left=raw['Even_visited']
        assert left.shape==(32,192)
        eq(raw['Mix_ids'],raw['Exact_ids'])
        assert not np.array_equal(raw['Mix_choice'],raw['Exact_choice'])
    return raw,builds,errors,(tree,post,costs)


def qualify(cfg,models,ranker,banks,lib):
    from test_recsa_mixcost import checks
    checks(lib)
    cfg['proof']=[]
    for b,bank in enumerate(banks):
        samples,built,errors,_=check_bank(lib,models,ranker,bank,True)
        cfg['proof'].append(dict(saved={k:fingerprint(v) for k,v in samples.items()},errors=errors,
                                 tree=built['tree'],postings=built['lex']))
        print('Matched all ten paths and damaged control',b,flush=True)
    cfg['observations']=observations(data.SPEC,dict(archives=(0,len(cfg['archives'])),
        panels=(0,2),tree=(0,64),lex=(0,64),mix=(0,64),damage=(0,2),timing=(0,5)))


def study(out,models,ranker,banks,lib,verify):
    stores=[]
    raw,errors,builds={},{},[]
    logpath=out/'timings.json'
    for b,bank in enumerate(banks):
        values,record,errors[str(b)],store=check_bank(lib,models,ranker,bank)
        builds.append(record)
        stores.append(store)
        raw[str(b)]=save(out/(str(b)+'.npz'),values,verify)
        print('Full outputs verified on bank',b,flush=True)
    if not verify:
        write(logpath,dict(build=builds,**timing.measure(models,ranker,banks,stores)))
    log=load(logpath)
    for actual,ref in zip(builds,log['build'],strict=True):
        eq(actual['tree'],ref['tree'])
        for k in ('keys','links','table','post','weights','flags','obj','rows'):
            assert actual['lex'][k]==ref['lex'][k]
    summary=timing.summarize(log)
    return dict(raw=raw,deviation=errors,time_sha=digest(logpath),results=summary,
                **timing.verdict(summary))


@torch.no_grad()
def main(mode,out,root):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    cfg,models,ranker,banks=data.setup(root)
    lib,cfg['compiled']=index.compile_module()
    out.mkdir(parents=True,exist_ok=True)
    gate=out/'setup.json'
    if mode=='preflight':
        qualify(cfg,models,ranker,banks,lib)
        assert data.prior.frozen(models,ranker)==cfg['frozen']
        write(gate,cfg)
        return
    approved=load(gate)
    assert all(approved[k]==v for k,v in cfg.items())
    assert all(v['value']==0 for v in approved['observations'])
    verify=mode=='verify'
    result=study(out,models,ranker,banks,lib,verify)
    result['setup']=digest(gate)
    assert data.prior.frozen(models,ranker)==cfg['frozen']
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print('F565 primary',result['decision'],'compiled advantage',result['optimized'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
