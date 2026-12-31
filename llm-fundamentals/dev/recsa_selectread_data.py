"""F573. Bind the Mix winners and both available and missing outcomes."""
import numpy as np
import torch

import recsa_mixcost_data as prior
from recsa_calibration_data import restore
from recsa_fastpost_data import panel as banks
from recsa_stream_read import cosine
from recsa_utility_data import archive, reader
from recsa_utility_model import start
from subword_common import HERE,digest,load,fingerprint,vector

SPEC = HERE.parent/'tasks/00561-recsa-selectread.json'
PIN = '5be8bcbbaf393d1036bd45ea1408e7479ea044f71989d4048a73dc53ad366eec'
CODE = ('recsa_selectread','recsa_selectread_data','recsa_selectread_read',
        'recsa_selectread_stats','test_recsa_selectread','audit573')
eq = np.testing.assert_array_equal


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=2.e-11)


def bind(root):
    cfg,paths = prior.bind(root)
    p = paths[565] = root/'exp_00565/001_mixcost'
    scores = load(p/'verified.json')
    assert digest(p/'verified.json') == PIN and scores == load(p/'scores.json')
    assert scores['setup'] == digest(p/'setup.json') and scores['decision']=='success'
    ref = load(p/'setup.json')
    assert all(ref[k] == v for k,v in cfg.items())
    cfg['archives']['565'] = PIN
    cfg['spec_sha256'] = digest(SPEC)
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in CODE})
    cfg['frozen'] = [ref['frozen'][i] for i in (0,2)]
    return cfg,paths


def top(ids,scores):
    assert ids.shape == scores.shape and np.isfinite(scores).all()
    rank = np.argsort(-scores,axis=1,kind='stable')[:,:2]
    winners = np.take_along_axis(ids,rank,axis=1)
    best,next_best = np.take_along_axis(scores,rank,axis=1).T
    return winners,best-next_best


def panel(paths):
    packet,order = restore(paths[542],load(paths[542]/'setup.json'))
    rows = []
    for b,v in enumerate(banks(paths,'542')):
        keys = ['ids','choice','scores','features','cost']
        z = archive(paths[565],str(b),*['Mix_'+k for k in keys])
        prefix = str(b)+'_Mix_'
        f = archive(paths[555],'search',*[prefix+k for k in ('ids','choice','values','features')])
        for k in ('ids','choice','features'):
            eq(z['Mix_'+k],f[prefix+k])
        close(z['Mix_scores'],f[prefix+'values'])
        assert z['Mix_scores'].shape==(3072,16)
        choice,gap = top(z['Mix_ids'],z['Mix_scores'])
        eq(choice,z['Mix_choice'])
        group = packet['bank'][b]
        hit = group[choice]==order[:,None]
        present = np.isin(order,group)
        assert np.all(choice[:,0]!=choice[:,1]) and not hit[~present].any()
        rows.append(dict(choice=choice,gap=gap,present=present,hit=hit,q=v['q'],y=v['y'],
                         records=v['x'][choice],cosine=cosine(v['key'][choice],v['v']),
                         recent=v['ref']['Recent'],both=z['Mix_cost']))
    a = {k:np.concatenate([row[k] for row in rows]) for k in rows[0]}
    for k in ('q','y','recent'):
        eq(rows[0][k],rows[1][k])
    eq(rows[0]['present'],~rows[1]['present'])
    eq(a['hit'].sum(0),[1133,186])
    first = np.arange(3072)+3072*(~rows[0]['present'])
    a['pairs'] = np.stack((first,(first+3072)%6144))
    full = archive(paths[555],'Mix')
    base = archive(paths[549],'Even-Shared','reference','read')
    eq(base['read'][:,0],a['recent'])
    close(full['cost'],a['both'])
    full.update(reference=base['reference'],read=np.concatenate((a['recent'][:,None],full['read']),1))
    return a,full


def frozen(models):
    return [fingerprint(vector(m).cpu().numpy()) for m in (models[0],models[1][3])]


def setup(root):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.mha.set_fastpath_enabled(False)
    torch.cuda.set_per_process_memory_fraction(.28)
    cfg,paths = bind(root)
    cfg.update(device=torch.cuda.get_device_name(),torch=str(torch.__version__),numpy=np.__version__)
    assert '4090' in cfg['device']
    lm = reader(paths[258])
    head = start()
    head.load_state_dict(torch.load(paths[524]/'Utility.pt',map_location='cpu',weights_only=True))
    head.eval().requires_grad_(False)
    with np.load(paths[524]/'training.npz') as p:
        models = (lm,(p['mean'],p['scale'],None,head,None))
    assert cfg['frozen'] == frozen(models)
    return cfg,models,*panel(paths)
