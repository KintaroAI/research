"""F582. Fit and reserve the alarm budget before replaying F579 returns."""
from pathlib import Path
import sys
import numpy as np

import recsa_changeprice_data as data
import recsa_changeprice_model as model
import recsa_changeprice_score as score
from recsa_echo_index import compile_cpp
from recsa_mining import save
from subword_common import digest,load,observations,write

eq = np.testing.assert_array_equal


def qualify(cfg,paths,lib):
    from test_recsa_changeprice import tests
    tests()
    rows = data.early(paths)
    counts = {}
    for tag,r in rows.items():
        included,labels = model.masks(tag,r)
        assert included.any()
        count = int(labels[included].sum())
        assert (count>0)==(tag=='Interrupted')
        counts[tag] = [int(included.sum()),count]
    rule = dict(b=np.r_[0.,np.linspace(-.2,.2,102)],mean=np.zeros(102),sd=np.ones(102))
    budgets = model.calibrate(rows['Stories'],rule)
    assert budgets['limit']>budgets['four'] and min(budgets['admitted'].values())>budgets['four']
    for tag in score.TRIPLE:
        r,ctrl = data.panel(paths,tag,32)
        take,signals = model.deploy(r,rule,budgets['threshold'])
        raw,_,_ = score.evaluate(lib,tag,r,ctrl,take)
        for k,v in take.items():
            tree = r['Tree'].copy()
            tree.reshape(-1,32)[~v.ravel()] = np.nan
            eq(score.forecast(lib,r|dict(Tree=tree),k,v),raw[k])
        altered = dict(r)
        for k in ('Local','Local512','Local32','Local96'):
            altered[k] = r[k].copy()
            altered[k].reshape(-1,512)[:,256:] = 42.
        other,z = model.deploy(altered,rule,budgets['threshold'])
        for k in take:
            eq(other[k][:,:9],take[k][:,:9])
            eq(z[k][:,:9],signals[k][:,:9])
    cfg['eligible'] = counts
    cfg['observations'] = observations(data.SPEC,dict(archives=(0,len(paths)),windows=(0,3072),
                               timing=(0,16),prior=(0,3),policy=(0,4),scoring=(0,4)))
    print('Verified chronological separation, labeled eligibility, F581 replay, damage and budget controls.')


def study(out,paths,lib,verify):
    rows = data.early(paths)
    rule,counts = model.training(rows)
    budget = model.calibrate(rows['Stories'],rule)
    del rows
    assert counts['Interrupted']['positive']>0
    frozen = {**rule,'cuts':np.array([budget['threshold'][k] for k in model.RULES])}
    files = dict(fit=save(out/'fit.npz',frozen,verify))
    print('Fit and thresholds frozen on F564 and F567',counts,budget,flush=True)
    previous = load(paths[581]/'verified.json')
    table,groups = {},{}
    for tag in score.TRIPLE:
        r,ctrl = data.panel(paths,tag)
        take,signals = model.deploy(r,rule,budget['threshold'])
        raw,table[tag],groups[tag] = score.evaluate(lib,tag,r,ctrl,take)
        for k in data.CONTROLS:
            assert table[tag][k]==previous['table'][tag][k],k
        raw.update({k+'Score':v for k,v in signals.items()})
        files[tag] = save(out/(tag+'.npz'),raw,verify)
        print('Matched F581 controls and replayed all new alarms',tag,flush=True)
    tests = score.decisions(groups)
    for k in data.CONTROLS:
        assert previous['cases'][k]==tests['cases'][k]
    return dict(files=files,table=table,training=counts,budget=budget,**tests)


def main(mode,out,root):
    paths,cfg = data.bind(root)
    lib = compile_cpp()
    out.mkdir(parents=True,exist_ok=True)
    gate = out/'setup.json'
    if mode=='preflight':
        qualify(cfg,paths,lib)
        write(gate,cfg)
        return
    prior = load(gate)
    assert all(prior[k]==v for k,v in cfg.items()) and all(v['value']==0 for v in prior['observations'])
    verify = mode=='verify'
    result = study(out,paths,lib,verify)
    result['setup'] = digest(gate)
    for tag,t in result['training'].items():
        assert prior['eligible'][tag]==[t['n'],t['positive']]
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print('F582',result['decision'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:4]))
