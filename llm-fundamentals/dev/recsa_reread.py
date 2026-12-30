"""F445. Compare the same retrieved address at long and short range."""
from pathlib import Path
import sys
import numpy as np
import recsa_locate as prior
from recsa_locate import dist,ev,contrast
import recsa_splice as splice
from subword_common import HERE,digest,load,write,observations

SPEC = HERE.parent/'tasks/00433-recsa-reread.json'
MODULES = prior.MODULES+['recsa_splice','recsa_reread','test_recsa_reread','audit445']


def score(model,pools,rows,exact,y,scores):
    results,raw,wins = {},{},dict(Forced=ev.wins(dict(scores=scores)))
    for k,ids in rows.items():
        out = dist.prompt.evaluate(model,ids,np.full(len(ids),1023),np.full(len(ids),967),y,pools)
        raw[k+'_inputs'] = ids.astype('u2')
        raw[k+'_scores'] = out['scores']
        wins[k] = ev.wins(out)
        same = np.all(ids[:,0]==ids[:,1],axis=1)
        assert not np.any(wins[k][same])
    for k,w in wins.items():
        results[k] = dict(wins=int(w.sum()),success_exact=int(w[exact].sum()))
    results['exact'] = int(exact.sum())
    results['change'] = {k:contrast(wins['Copy'],v) for k,v in wins.items() if k!='Copy'}
    return results,raw


def main(mode,out,*argv):
    setup,panel,models = dist.sources(SPEC,MODULES,*argv[:-3])
    model,pools = models['Learned']
    f257,f431,f438,f441 = argv[0],*argv[-3:]
    for name,folder in [('f431',f431),('f438',f438),('f441',f441)]:
        record = load(folder/'verified.json')
        prev = load(folder/'setup.json')
        assert record==load(folder/'scores.json') and record['setup']==digest(folder/'setup.json')
        assert all(setup['code'][k]==v for k,v in prev['code'].items())
        setup[name] = digest(folder/'verified.json')
    assert record['raw']==digest(f441/'outputs.npz') and prev['f431']==setup['f431']
    assert load(f431/'verified.json')['raw']==digest(f431/'predictions.npz')
    lookup = dict(np.load(f441/'outputs.npz'))
    out.mkdir(exist_ok=True,parents=True)
    pilot = mode=='preflight'
    if not pilot:
        trial = load(out/'setup.json')
        assert all(setup[k]==trial[k] for k in setup) and all(o['value']==0 for o in trial['observations'])
    results,raw = {},{}
    for name,(x,q,cue,tgt),old in prior.earlier.inputs(panel,f257,f431):
        if name=='Base':
            anchor = dist.prompt.evaluate(model,x,q,cue,tgt,pools)
            np.testing.assert_array_equal(anchor['scores'],old['scores'])
            continue
        gap = name.startswith('Gap')
        p = name+'_'
        np.testing.assert_array_equal(q,lookup[p+'q'])
        np.testing.assert_array_equal(cue,lookup[p+'cue'])
        positions = lookup[p+'positions']
        chosen = {k:positions[lookup[p+arm+'_index'][:,0]] for k,arm in [('Copy','Learned'),('Wrong','Shift')]}
        if gap:
            chosen['Supplied'] = cue
        if pilot:
            splice.check(x,q,chosen,gap)
            continue
        rows = splice.inputs(x,q,chosen,gap)
        results[name],entries = score(model,pools,rows,chosen['Copy']==cue,tgt,lookup[p+'Learned_scores'])
        raw.update({p+k:v for k,v in entries.items()})
        raw.update({p+'source':x.astype('u2')})
        print(name,results[name],flush=True)
    if pilot:
        splice.examples()
        setup['observations'] = observations(SPEC,dict(archives=(0,3),prompts=(0,512),
                           anchor=(0,128),splice=(0,512),pilot=(0,2)))
        write(out/'setup.json',setup)
        return
    path = out/'outputs.npz'
    if mode=='verify':
        check = dict(np.load(path))
        assert raw.keys()==check.keys()
        for k in raw:
            np.testing.assert_array_equal(raw[k],check[k])
    else:
        assert mode=='run'
        np.savez(path,**raw)
    result = splice.judge(results['Gap4096'],results['Lead4096'],results['Gap16384'])
    write(out/('verified.json' if mode=='verify' else 'scores.json'),dict(
        results,setup=digest(out/'setup.json'),raw=digest(path),decision=result))
    print(result)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
