"""F452. Evaluate fixed routing on different development interruptions."""
from pathlib import Path
import sys
import numpy as np
import recsa_near as before
import recsa_transfer as test
from recsa_transfer import earlier,dist,splice
from subword_common import HERE,digest,load,write,observations

SPEC = HERE.parent/'tasks/00440-recsa-unseen.json'
MODULES = before.MODULES+['recsa_transfer','recsa_unseen','test_recsa_unseen','audit452']


def check(model,pools,f431,f441,f445,f450):
    old,views,read = [dict(np.load(f/'outputs.npz')) for f in (f441,f445,f450)]
    tgt = np.load(f431/'predictions.npz')['tgt']
    for name in before.CASES:
        p = name+'_'
        d = dict(exact=old[p+'Learned_index'][:,0],remote=old[p+'Learned_rank'],
                 local=read[p+'near'],ends=read[p+'ends'])
        d['tree'] = d['exact']
        forecasts = {k:views[p+k+'_scores'] for k in ['Recent','Copy','Wrong']}
        forecasts['Tree'] = forecasts['Copy']
        for k in ('Recent','Copy'):
            z = test.read(model,pools,views[p+k+'_inputs'][:4],tgt[:4])
            np.testing.assert_array_equal(z,forecasts[k][:4])
        mixed = test.combine(d,forecasts)
        for k in ('Local','Relative'):
            np.testing.assert_array_equal(mixed[k],read[p+k])
            count = test.ev.wins(dict(scores=mixed[k])).sum()
            assert count==load(f450/'verified.json')[name]['wins'][k]
    test.examples()


def main(mode,out,*args):
    setup,panel,models = dist.sources(SPEC,MODULES,*args[:-6])
    model,pools = models['Learned']
    f431,_,f441,f445,_,f450 = args[-6:]
    for name,f in [('f431',f431),('f441',f441),('f445',f445),('f450',f450)]:
        record = load(f/'verified.json')
        prev = load(f/'setup.json')
        assert record==load(f/'scores.json') and record['setup']==digest(f/'setup.json')
        assert all(setup['code'][k]==v for k,v in prev['code'].items())
        assert record['raw']==digest(f/('predictions.npz' if name=='f431' else 'outputs.npz'))
        setup[name] = digest(f/'verified.json')
        if name=='f441':
            assert prev['pairs']==digest(f/'pairs.npz')
            assert record['training']['weights'][-1]==digest(f/'lookup-8192.pt')
    assert prev['f441']==setup['f441'] and prev['f445']==setup['f445']
    data = test.sample(panel,args[0])
    lex = dict(np.load(f441/'pairs.npz'))
    predictor = earlier.embed(f441)
    out.mkdir(exist_ok=True,parents=True)
    pilot = mode=='preflight'
    if pilot:
        check(model,pools,f431,f441,f445,f450)
    else:
        adm = load(out/'setup.json')
        assert all(adm[k]==v for k,v in setup.items()) and all(o['value']==0 for o in adm['observations'])
    raw,records = dict(data),{}
    for name in before.CASES:
        x,q,cue = test.history(data,name,pilot)
        d,k,h = test.search(x,q,predictor,lex,pilot)
        test.lookup(d,k,h,pilot)
        addr = test.positions(d)
        gap = name.startswith('Gap')
        if pilot:
            splice.check(x,q,addr,gap)
            print('Checked',name,len(d['positions']),len(d['near']),flush=True)
            continue
        rows = splice.inputs(x,q,addr,gap)
        views = {arm:test.read(model,pools,v,data['tgt']) for arm,v in rows.items()}
        predictions = test.combine(d,views)
        raw.update({name+'_'+key:v for key,v in dict(d,keys=k,queries=h,**predictions).items()})
        for arm,v in rows.items():
            raw[name+'_'+arm+'_ids'] = v.astype('u2')
        for arm,key in [('Relative','exact'),('Bounded','tree')]:
            raw[name+'_'+arm+'_weight'] = np.exp2(-np.logaddexp2(0.,-test.weight(d,key)))
        print(name,{k:int(test.ev.wins(dict(scores=v)).sum()) for k,v in predictions.items()},flush=True)
        records[name] = cue,d,predictions
    if pilot:
        setup['observations'] = observations(SPEC,dict(archives=(0,4),prompts=(0,384),transfer=(0,4),
                                           causal=(0,1536),tree=(0,3),decision=(0,3)))
        write(out/'setup.json',setup)
        return
    report = test.summarize(records)
    path = out/'outputs.npz'
    if mode=='verify':
        saved = dict(np.load(path))
        assert saved.keys()==raw.keys()
        for k,v in raw.items():
            np.testing.assert_array_equal(v,saved[k])
    else:
        assert mode=='run'
        np.savez(path,**raw)
    decision = test.judge(report)
    write(out/('verified.json' if mode=='verify' else 'scores.json'),dict(
        report,setup=digest(out/'setup.json'),raw=digest(path),decision=decision,
        sentences=int(sum(data['sentence']))))
    print(decision)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
