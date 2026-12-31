"""F580. Recalibrate only single-passage starting weights under frozen F576 decisions."""
from pathlib import Path
import sys

import numpy as np

import recsa_firstprior_data as data
import recsa_firstprior_model as model
from recsa_firstprior_stats import assess
from recsa_sharedprice_stats import summary
from recsa_utility import save
from recsa_utility_model import issued
from subword_common import digest,fingerprint,load,observations,write

eq,close = data.eq,data.close


def original(d):
    p,views = d['mass'],d['view']
    first = model.sequential(p,views)
    close(first,d['cost'])
    close(first.sum(1),model.total(p,*model.sequence(views)))
    if 'both' in d:
        close(issued(d['both_w'],d['all_views']),d['both'])
    return float(np.max(np.abs(first-d['cost'])))


def qualify(cfg,paths):
    from test_recsa_firstprior import checks
    checks()
    train,a = data.fitting(paths),data.evaluation(paths)
    proof = []
    for d in (train,a):
        p,views = d['mass'],d['view']
        base = model.sequential(p,views)
        altered = views.copy()
        altered[:,:,16:] += 1.
        moved = model.sequential(p,altered)
        eq(base[:,:16],moved[:,:16])
        assert not np.array_equal(moved[:,16:],base[:,16:])
        damaged = model.sequential(np.roll(p,1),views)
        assert not np.allclose(damaged,base,atol=2.e-11,rtol=0)
        proof.append(dict(matched=original(d),first=fingerprint(base),damaged=fingerprint(damaged)))
    cfg['pilot'] = proof
    cfg['observations'] = observations(data.SPEC,dict(archives=(0,len(cfg['archives'])),
        separation=(0,6144),original=(0,12288),damage=(0,2),likelihood=(0,2),schedule=(0,96),fit=(0,3)))
    print('Reproduced First, Both, fixed rankings, causal and damaged controls on CPU.')


def study(out,paths,verify):
    training = data.fitting(paths)
    errors = dict(training=original(training))
    grid,fits = model.fit(training['mass'],training['view'])
    print('Frozen choices using only F478 First outcomes.',flush=True)
    a = data.evaluation(paths)
    errors['test'] = original(a)
    values = {'grid':grid}
    methods = {}
    for k,rule in fits.items():
        p = model.calibrate(a['mass'],rule['slope'],rule['intercept'])
        first = model.sequential(p,a['view'])
        close(first.sum(1),model.total(p,*model.sequence(a['view'])))
        values[k+'_mass'] = p
        values[k+'_cost'] = first
        methods[k] = assess(a,p,first)
        if k=='Original':
            for name in data.ARMS:
                close(np.where(a['take'][name][:,None],a['both'],first),a['original'][name])
                close(methods[k]['rows'][name]['effects']['gain'],0.)
    h = save(out/'priors.npz',values,verify)
    recent = a['view'][:,0]
    both = summary((recent-a['both'])[a['ix']])
    both['work'] = a['work']['Both']
    counts = {k:int(((v['mass']/.75<1.e-12)|(v['mass']/.75>1.-1.e-12)).sum())
              for k,v in [('training',training),('test',a)]}
    status = methods['Calibrated']['status']
    return dict(raw=dict(priors=h),deviation=errors,clip=counts,fits=fits,
                recent=float(recent.mean()),both=both,methods=methods,
                status=status,decision=status['Visible']['decision'])


def main(mode,out,root):
    cfg,paths = data.bind(root)
    out.mkdir(parents=True,exist_ok=True)
    gate = out/'setup.json'
    if mode=='preflight':
        qualify(cfg,paths)
        write(gate,cfg)
        return
    approved = load(gate)
    assert all(approved[k]==v for k,v in cfg.items()) and all(x['value']==0 for x in approved['observations'])
    verify = mode=='verify'
    r = study(out,paths,verify)
    r['setup'] = digest(gate)
    if verify:
        assert r==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),r)
    print('F580',r['status'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
