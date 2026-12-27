"""F00092. Repeat three update budgets on new passages from the same two generators."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

import quarter_parent as q
from quarter_parent import p, te, pair, WARM

mt=pair.ex.mt
SWAP=p.swapped.TABLE


def prior_passages(previous):
    train,probe,_=mt.corpora()
    earlier,tests,_=pair.ex.corpus()
    seen={f'{label}-{k}':v for label,part in [('train',train),('probe',probe)] for k,v in part.items()}
    for i,k in enumerate('SG'):
        perm=np.random.default_rng(2740+i).permutation(pair.ex.ROWS)
        seen['early-'+k]=earlier[k][np.argsort(perm)].tobytes()
        seen['end-'+k]=tests['end-'+k].tobytes()
        for prefix,name in [('early-',k),('end-','end-'+k)]:
            assert te.digest(seen[prefix+k])==pair.ex.CHECK[name]
    rows,record=p.stories()
    assert all(previous['data'][k]==v for k,v in record.items())
    offsets=te.starts(WARM*te.T+1,WARM//te.BATCH,2903).flatten().argsort()
    raw=p.swapped.reverse_blocks(rows[offsets].numpy().astype(np.uint8))
    assert te.digest(raw)==record['selected']
    seen['first-returns-G']=raw
    return seen


def protect(seen):
    # An arbitrary offset match after swapping is also a match before swapping
    # when the same transposition is applied to the reference.
    return {**seen,**{'translated-'+k:v.translate(SWAP) for k,v in seen.items()}}


def blocks(raw,seed):
    assert len(raw)==te.T*WARM+1
    starts=te.starts(len(raw),WARM//te.BATCH,seed).flatten()
    assert torch.equal(starts.sort().values,torch.arange(0,len(raw)-1,te.T))
    rows=torch.tensor(list(raw))[starts[:,None]+torch.arange(te.T+1)]
    assert p.swapped.reverse_blocks(rows[starts.argsort()].numpy().astype(np.uint8))==raw
    return rows,te.digest(starts.numpy().tobytes())


def fresh(previous):
    prior=prior_passages(previous)
    data=mt.stories('data03',20000)
    assert set(data)=={'G','H'}
    output,info={},{}
    for tag,key,seed in [('G','G',2913),('X','H',2914)]:
        raw=data[key]
        selected,clean=mt.clean_probe(raw,protect(prior),WARM*te.T+1)
        changed=selected.translate(SWAP) if tag=='X' else selected
        pair.ex.verify(key,selected,prior)
        if tag=='X':
            pair.ex.verify(tag,changed,prior)
            assert changed.translate(SWAP)==selected
        prior[tag+'-fresh']=changed
        output[tag],permutation=blocks(changed,seed)
        info[tag]=dict(clean=clean,seed=seed,order=permutation,source=te.digest(raw),
                       plain=te.digest(selected),train=te.digest(changed))
    return p.mix(output['G'].cuda(),output['X'].cuda()),info


def compare(a,label,seed,old,seq,state,prob,tests):
    parent=old['parent']
    initial=old['initial']
    np.testing.assert_array_equal(prob,old['prior'])
    results={}
    logs={}
    for mode in ('live','skip'):
        results[mode],logs[mode]=p.arm(a,label,state,seed,parent,mode,initial,seq,prob,tests)
        if results[mode]['end']!=len(p.LABELS):
            return dict(arms=results,stopped=mode,role=old['role'],passed=False)
    wins=np.flatnonzero(logs['live']['leader']==parent)
    match=int(wins[0])+1 if len(wins) else len(seq)
    for k in ('losses','leader','routed','priors'):
        np.testing.assert_array_equal(logs['live'][k][:match],logs['skip'][k][:match])
    local=copy.copy(a)
    local.control=a.out  # Match the new Skip path through the fourth parent win.
    control=dict(parent=parent,role=old['role'],arms=results,initial=initial,prior=old['prior'])
    z=q.quarter(local,label,seed,control,state,prob,seq,tests)
    results['quarter']=z
    return dict(**control,decision=z['decision'],shared=match,passed=z['decision']['passed'],
                stopped='quarter' if z['end']<len(seq) else None)


def experiment(a):
    te.configure()
    if a.action=='run':
        a.out.mkdir(exist_ok=True,parents=True)
        if any(a.out.iterdir()):
            raise FileExistsError('Choose an empty folder')
    inputs={k:(getattr(a,k)/'summary.json').read_bytes() for k in
            ('base','second','pilot','repeat','control','cadence')}
    hashes={k:te.digest(v) for k,v in inputs.items()}
    previous=json.loads(inputs['control'])
    cadence=json.loads(inputs['cadence'])
    assert previous['script']==te.digest(Path(p.__file__).read_bytes())
    assert cadence['script']==te.digest(Path(q.__file__).read_bytes())
    assert cadence['source']==hashes['control'] and cadence['period']==q.PERIOD
    assert all(hashes[k]==v for k,v in previous['source'].items())
    incoming,metadata=fresh(previous)
    report=dict(source=hashes,script=te.digest(Path(__file__).read_bytes()),data=metadata,
                period=q.PERIOD,cases={},device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    for first,ref in [('base','pilot'),('second','repeat')]:
        base,original=json.loads(inputs[first]),json.loads(inputs[ref])
        seed=base['seed']
        h,tests,_,order=pair.data(seed)
        tests['H']=p.swapped.swap(tests['H'])
        assert order['order']==previous['data'][str(seed)]['order']
        for key in ('SG','GS'):
            state,prior,_=p.start(getattr(a,first),original,base,seed,key,p.swapped.swap(h),tests)
            label=str(seed)+'-'+key
            old=previous['cases'][label]
            result=compare(a,label,seed,old,incoming,state,prior,tests)
            result['original']=cadence['cases'][label]['decision']
            report['cases'][label]=result
    primary=[v for v in report['cases'].values() if v['role']=='G']
    assert len(primary)==3
    report['passed']=all(v['passed'] for v in primary)
    if a.action=='run':
        te.save_json(a.out,report)
    else:
        assert report==json.loads((a.out/'summary.json').read_text())


def page(a):
    data=json.loads((a.out/'summary.json').read_text())
    template=Path(__file__).with_name('quarter_parent.html.in').read_text()
    if any(v['stopped'] for v in data['cases'].values()):
        from html import escape
        records={k:v['stopped'] for k,v in data['cases'].items()}
        output=('<!doctype html><html lang="en"><meta charset="utf-8"><title>F00092</title>'
                '<h1>Stopped early</h1><p>A test exceeded 0.15 damage by 128.</p>'
                '<pre>'+escape(json.dumps(records,indent=2))+'</pre></html>')
    else:
        output=template.replace('F00091','F00092').replace('Learning once per four wins','Return to new passages')
        output=output.replace('A team of three predictors','On a second set of fresh passages, a team of three predictors')
        output=output.replace('__CASES__',json.dumps(data['cases'],allow_nan=False))
    (a.out/'comparison.html').write_text(output)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for name in ('base','second','pilot','repeat','control','cadence','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    args=cli.parse_args()
    if args.action=='page':
        page(args)
    else:
        experiment(args)
