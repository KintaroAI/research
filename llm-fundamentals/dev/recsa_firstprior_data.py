"""F580. Fit with F478 First inputs only and preserve F576's F542 schedules."""
import numpy as np

import recsa_secondvalue_data as before
from recsa_secondvalue_model import quota,random_half
from recsa_selectread_stats import accounting
from recsa_utility_data import archive
from subword_common import HERE,digest,load

SPEC = HERE.parent/'tasks/00568-recsa-firstprior.json'
PIN = '35ade3da03d35f5ff8271ac003a0c610a0b22349d4d081dd764b811bb8687837'
MODULES = ('recsa_firstprior','recsa_firstprior_data','recsa_firstprior_model',
           'recsa_firstprior_stats','test_recsa_firstprior','audit580')
ARMS = ('First','Visible','Address','Random')
eq,close = before.eq,before.close


def bind(root):
    cfg,paths = before.bind(root)
    p = paths[576] = root/'exp_00576/001_secondvalue'
    r,s = load(p/'verified.json'),load(p/'setup.json')
    assert digest(p/'verified.json')==PIN and r==load(p/'scores.json')
    assert r['setup']==digest(p/'setup.json') and all(s[k]==v for k,v in cfg.items())
    cfg['separate'] = before.separation(paths)
    assert s['separate']==cfg['separate']
    cfg['archives']['576'] = PIN
    cfg['spec_sha256'] = digest(SPEC)
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in MODULES})
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    cfg.update(numpy=np.__version__)
    return cfg,paths


def single(view,w,cost):
    n = len(cost)
    assert n==6144 and view.shape==(n,2,32) and cost.shape==(n,32)
    eq(w[:,2],0.)
    close(w.sum(1),1.)
    assert np.isfinite(view).all() and np.isfinite(w).all()
    assert (w[:,1]>=0).all() and (w[:,1]<=.75).all()
    return dict(mass=w[:,1].copy(),view=view.copy(),cost=cost)


def fitting(paths):
    # Deliberately drop the second forecast, all gate fields and source identities.
    z = archive(paths[576],'training','First_w','First_cost','read')
    return single(z['read'][:,:2],z['First_w'],z['First_cost'])


def evaluation(paths):
    raw = archive(paths[576],'evaluation')
    saved = load(paths[576]/'verified.json')
    anchor = archive(paths[573],'trace','pairs','First_cost','Both_cost','RandomHalf_take')
    recent = archive(paths[549],'Even-Shared','read')['read'][:,0]
    older = archive(paths[555],'Mix','read','cost','w')
    all_views = np.concatenate((recent[:,None],older['read']),1)
    ix = anchor['pairs']
    eq(np.sort(ix.ravel()),np.arange(6144))
    eq(recent[ix[0]],recent[ix[1]])
    for k in ('Both','First'):
        close(raw[k+'_cost'],anchor[k+'_cost'])
    close(raw['Both_cost'],older['cost'])
    close(raw['Both_w'],older['w'])
    eq(raw['Random_take'],random_half())
    eq(raw['Random_take'],anchor['RandomHalf_take'])
    work,take,original = {},{},{}
    for k in (*ARMS,'Both'):
        used = take[k] = raw[k+'_take']
        if k in ('Address','Visible'):
            eq(used,np.concatenate([quota(s) for s in raw[k+'_score'].reshape(-1,64)]))
        eq(used.reshape(-1,64).sum(1),{'Both':64,'First':0}.get(k,32))
        work[k] = accounting(used,raw[k+'_counts'])
        assert saved['rows'][k]['work']==work[k]
        original[k] = raw[k+'_cost']
        for key in ('cost','w'):
            close(raw[k+'_'+key],np.where(used[:,None],raw['Both_'+key],raw['First_'+key]))
    a = single(all_views[:,:2],raw['First_w'],raw['First_cost'])
    a.update(ix=ix,take=take,original=original,work=work,both=raw['Both_cost'],
             all_views=all_views,both_w=raw['Both_w'])
    return a
