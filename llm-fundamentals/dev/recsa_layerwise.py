"""F480. Exactly match F435 Long while replacing selected tree layers with local attention."""
from pathlib import Path
import sys
import numpy as np
import torch

import recsa_blocks as blocks
import recsa_length as length
from recsa_length import train,fit,fast,prompt
from subword_common import HERE,digest,load,observations,vector,write

SPEC = HERE.parent/'tasks/00468-recsa-layerwise.json'
MODULES = length.MODULES+['recsa_layerwise','recsa_blocks','test_recsa_layerwise','audit480']
eq = np.testing.assert_array_equal


def reach(raw,local=False):
    summary = {}
    measures = length.measures(raw)
    for name in length.CASES:
        mask = blocks.outside(raw[name+'_q'],raw[name+'_cue'])
        wins = measures[name]
        summary[name] = dict(far=int(mask.sum()),outside=int(wins[mask].sum()),inside=int(wins[~mask].sum()))
        if local:
            s = raw[name+'_scores'][mask]
            eq(s[:,0],s[:,1])
            assert not wins[mask].any()
    return summary


def change(raw,baseline):
    a,b = map(length.measures,(raw,baseline))
    return {k:length.interval((a[k]-b[k])*(1 if k in length.CASES else -1)) for k in a}


def controls(cfg,old,idx,rate):
    scores = load(old/'verified.json')
    setup = load(old/'setup.json')
    assert scores==load(old/'scores.json') and scores['setup']==digest(old/'setup.json')
    assert all(cfg['code'][k]==v for k,v in setup['code'].items())
    assert all(setup[k]==cfg[k] for k in ('device_id','f415','f420','f433','f431'))
    cfg['f435'] = digest(old/'verified.json')
    ref = {}
    for arm,name in [('LearnedLong','Tree'),('DenseLong','Dense')]:
        summary = scores[arm]
        raw = old/(arm+'.npz')
        assert summary['raw']==digest(raw)
        ref[name] = dict(np.load(raw))
        assert all(summary[k]==v for k,v in length.area(ref[name]).items())
        log = old/(arm+'-train.npz')
        assert summary['log']==digest(log)
        with np.load(log) as z:
            eq(z['indices'],idx)
            eq(z['rate'],rate)
    return ref,scores['LearnedLong']['validation'][0]


def qualify(base,pools,dev,batch,reference,prior,panel):
    import test_recsa_layerwise as tests
    tests.reference()
    tests.guards()
    snapshot = vector(pools)
    check = blocks.Split(base,pools,'TTTT')
    eq(train.validate(check,None,dev),reference)
    with np.load(prior/'predictions.npz') as f:
        raw = train.probe(check,None,panel,'Lead4096')
        eq(raw['scores'],f['Lead4096_Learned_scores'])
    for name,order in blocks.ORDERS.items():
        model = blocks.Split(base,pools,order)
        assert torch.equal(vector(model),vector(base))
        initial = train.validate(model,None,dev)
        assert max(initial)<4
        x = batch[0,:4096].view(1,-1)
        model.rot = prompt.bench.rotations(4096,'cuda')
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            y = model.hidden(model.table(x))
            for end in (127,128,129,2049):
                dirty = x.clone()
                dirty[:,end:] = (dirty[:,end:]+177)%10000
                assert torch.equal(model.hidden(model.table(dirty))[:,:end],y[:,:end])
            if order=='LLLL':
                dirty = x.clone()
                dirty[:,:128] = (dirty[:,:128]+177)%10000
                assert torch.equal(model.hidden(model.table(dirty))[:,640:],y[:,640:])
        length.check_update(model,None,batch[0],4096)
        assert torch.equal(vector(pools),snapshot)
        print(name,'validation before practice',initial)
    return observations(SPEC,dict(archives=(0,4),matched=(0,len(batch)),reference=(0,4),
                                  steps=(0,3),reach=(0,4),guards=(0,4)))


def train_checked(out,arm,model,batch,idx,rate,dev):
    from unittest.mock import patch
    check = train.validate
    def validation(*args):
        values = check(*args)
        assert np.isfinite(values).all() and max(values)<4
        return values
    with patch.object(train,'validate',validation):
        train.train(out,arm,model,None,batch,idx,rate,dev)


def main(mode,out,*args):
    f431,f433,f435 = args[-3:]
    setup,panel,models = fast.base.sources(SPEC,MODULES,*args[:-3])
    length.archives(setup,f431,f433)
    data = prompt.make(panel,args[0])
    idx,batch,rate = train.batches(args[0])
    dev,report = train.evalrows(args[0])
    refs,initial = controls(setup,f435,idx,rate)
    base,pools = models['Learned']
    fixed = vector(pools)
    out.mkdir(exist_ok=True,parents=True)
    path = out/'setup.json'
    if mode=='preflight':
        setup['observations'] = qualify(base,pools,dev,batch,initial,f431,data)
        write(path,setup)
        print('F435 inputs and scores, full tree, local blocks, causal history, gradients and updates passed.')
        return
    certified = load(path)
    setup['observations'] = certified['observations']
    assert certified==setup and not any(q['value'] for q in setup['observations'])
    replay = mode=='verify'
    result = dict(setup=digest(path),decision={},orders=blocks.ORDERS)
    for key,v in refs.items():
        result[key] = dict(**length.area(v),reach=reach(v))
    records = {}
    for arm,order in blocks.ORDERS.items():
        model = blocks.Split(base,pools,order)
        if not replay:
            assert not train.savepoint(out,arm,512).exists()
            train_checked(out,arm,model,batch,idx,rate,dev)
        raw,log = train.score(out,arm,model,None,dev,report,panel,data,replay)
        fit.verify_params(model,base.state_dict(),pools,fixed)
        records[arm] = raw
        result[arm] = dict(**log,**length.area(raw),reach=reach(raw,order=='LLLL'))
        print(arm,length.area(raw),'original outside',result[arm]['reach']['all'])
    refs['Local'] = records['LocalLong']
    for arm,raw in records.items():
        score = result[arm]
        score['paired'] = {k:change(raw,v) for k,v in refs.items()}
        result['decision'][arm] = blocks.decisions(score,result['Tree'],result['Dense'],
                    result['LocalLong'],score['paired'],score['reach']['all']['outside'])
    write(out/('verified.json' if replay else 'scores.json'),result)
    print(result['decision'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
