"""F546. Bind the frozen F478 RareKeys panel and all archived forecasts."""
import numpy as np
import torch

import recsa_calibration_data as calibration
import recsa_pointer_model as pointer
import recsa_stream_io as io
from recsa_utility_data import archive,transfer
from subword_common import HERE,digest,fingerprint,load,vector

SPEC = HERE.parent/'tasks/00534-recsa-sharedprice.json'
PIN = '59ef23f8e8bbadbb8d490f1e651bf09f87e2bf867cbb73b569200c887d7d57ca'
CODE = ('recsa_sharedprice','recsa_sharedprice_data','recsa_sharedprice_read',
        'recsa_sharedprice_stats','recsa_sharedprice_time','test_recsa_sharedprice','audit546')
eq = np.testing.assert_array_equal


def bind(root):
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    paths,cfg = calibration.bind(root)
    folder = paths[544] = root/'exp_00544/001_pointer'
    r = load(folder/'verified.json')
    assert digest(folder/'verified.json') == PIN and r == load(folder/'scores.json')
    assert digest(folder/'setup.json') == r['setup'] and digest(folder/'pred.npz') == r['raw']
    model = r['training']['Pointer']
    best = str(model['best'])
    weights = folder/f'Pointer-{best}.pt'
    assert digest(weights) == model['weights'][best]
    cfg['spec_sha256'] = digest(SPEC)
    cfg['archives']['544'] = PIN
    cfg['pointer'] = dict(best=model['best'],parameters=model['parameters'],sha=digest(weights))
    for k,h in load(folder/'setup.json')['code'].items():
        assert digest(HERE/(k+'.py')) == h
        cfg['code'][k] = h
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in CODE})
    return cfg,paths,weights


def panel(paths):
    left,right = transfer(paths[478])
    a = {k:np.concatenate((left[k],right[k])) for k in left}
    n = len(left['ask'])
    assert n == 3072 and len(right['ask']) == n
    ix = np.lexsort((a['ask'],~a['present'])).reshape(2,n)
    eq(a['ask'][ix],np.tile(np.arange(n),(2,1)))
    assert a['present'][ix[0]].all() and not a['present'][ix[1]].any()
    for k in ('query','target','suffix','shard'):
        eq(a[k][ix[0]],a[k][ix[1]])
    eq(np.bincount(a['shard'][ix[0]]),[1536,1536])
    assert (a['suffix']-a['located']).mean() >= .02
    a['pairs'] = ix
    with np.load(paths[544]/'pred.npz') as p:
        for k in ('ask','present','shard','suffix','located'):
            eq(p[k],a[k])
        eq(p['truth'],a['target'])
        a.update(pointer=p['Rare_Pointer'],gate=p['Rare_Pointer_gate'],copy=p['Rare_Pointer_copy'])
    past = io.arrays(paths[537]/'478-read.npz')
    reads = archive(paths[524],'478-reads')
    priors = archive(paths[524],'478-prior')
    eq(reads['read'][:,0],a['suffix'])
    a.update(views=reads['read'],three=a['suffix']-reads['Utility'],w=priors['Utility'],
             two=past['exact-cost'],collapsed=past['exact-weight'],
             single=past['approx-obs'],quick=past['approx-ref'])
    return a


def frozen(models):
    return io.frozen(models[:3])+[fingerprint(vector(models[3]).cpu().numpy())]


def setup(root):
    cfg,paths,weights = bind(root)
    info,_,_,_,_,models = io.setup(root)
    head = pointer.fresh('Pointer')
    head.load_state_dict(torch.load(weights,weights_only=True,map_location='cpu'))
    head.eval().requires_grad_(False)
    models = (*models,head,pointer.table(models[0]))
    cfg.update({k:info[k] for k in ('torch','numpy','device')})
    cfg['frozen'] = frozen(models)
    return cfg,paths,models,panel(paths)


def given(a,ix=slice(None)):
    return tuple(a[k][ix] for k in ('query','target','records','cosine'))


def check(a,ix,name,z):
    def close(x,y):
        np.testing.assert_allclose(x,y,atol=2.e-11,rtol=0)
    assert np.isfinite(z['cost']).all()
    if name == 'Recent':
        eq(z['cost'],a['suffix'][ix])
    elif name == 'Pointer':
        close(z['cost'],a['pointer'][ix])
        close(z['gate'],a['gate'][ix])
        eq(z['copy']>0,a['copy'][ix])
    else:
        eq(z['read'][:,0],a['suffix'][ix])
        if name in ('Three','Quick','Shared'):
            eq(z['read'],a['views'][ix])
        if name in ('Three','Two'):
            eq(z['observed'],a['observed'][ix])
            eq(z['reference'],a['reference'][ix])
            close(z['w'],a['w' if name == 'Three' else 'collapsed'][ix])
            close(z['cost'],a['three' if name == 'Three' else 'two'][ix])
        elif name == 'Quick':
            eq(z['observed'],a['single'][ix])
            eq(z['reference'],a['quick'][ix])
        elif name == 'Cosine':
            chosen = a['cosine'][ix].argmax(1)
            eq(z['read'][:,1],a['views'][ix][np.arange(len(chosen)),1+chosen])
