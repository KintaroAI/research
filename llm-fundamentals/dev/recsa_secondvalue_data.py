"""F576. Disjoint F478 RareKeys training and F542 Mix evaluation."""
import numpy as np
import torch

from freshnames_panel import documents
from recsa_liverank_data import panel as live
import recsa_selectread_data as previous
from recsa_stream_read import cosine
from recsa_utility_data import archive,reader
from recsa_utility_model import start
from subword_common import HERE,digest,load

SPEC = HERE.parent/'tasks/00564-recsa-secondvalue.json'
PIN = 'abf316ded4975cbecdbbf0eda512a08960d1cabc2b825ba337ca786d4c769940'
MODULES = ('recsa_secondvalue','recsa_secondvalue_data','recsa_secondvalue_model',
           'recsa_secondvalue_read','recsa_secondvalue_stats','test_recsa_secondvalue','audit576')
eq,close = previous.eq,previous.close


def bind(root):
    cfg,paths = previous.bind(root)
    p = paths[573] = root/'exp_00573/001_selectread'
    r,s = load(p/'verified.json'),load(p/'setup.json')
    assert digest(p/'verified.json')==PIN and r==load(p/'scores.json')
    assert r['setup']==digest(p/'setup.json') and all(s[k]==v for k,v in cfg.items())
    cfg['archives']['573'] = PIN
    cfg['spec_sha256'] = digest(SPEC)
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in MODULES})
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    return cfg,paths


def separation(paths):
    parts = []
    for n in (478,542):
        p = paths[n]
        s = load(p/'setup.json')
        assert digest(p/'rows.json')==s['origins'] and digest(p/'sources.npz')==s['sources']
        raw = archive(p,'sources')
        docs = set(documents(load(p/'rows.json')))
        rows = np.vstack((raw['active'][:,:128],raw['fill']))
        q = raw['active'][:,224:320]
        assert len(docs)==50944 and q.shape==(3072,96) and rows.shape==(50688,128)
        parts.append((docs,set(map(bytes,rows)),set(map(bytes,q))))
    info = {}
    for k,x,y in zip(('documents','passages','prompts'),*parts,strict=True):
        assert x.isdisjoint(y), (k,len(x&y))
        info[k] = [len(x),len(y)]
    return info


def training(paths):
    rows = []
    source = archive(paths[478],'sources')
    for i,d in enumerate(live(paths,'478')):
        tag = '478'+str(i)
        z = archive(paths[557],tag,'ids','scores','Recomputed','Recomputed-Shared')
        ref = d['anchor']
        eq(z['ids'],ref['ids'])
        close(z['scores'],ref['scores'])
        picks,gap = previous.top(z['ids'],z['scores'])
        eq(z['Recomputed'],picks)
        eq(picks,ref['pairs']['Found'])
        close(z['Recomputed-Shared'],ref['cost']['Found-Shared'])
        ids,bank = source['ask'][i],source['bank'][i]
        hit = bank[picks]==ids[:,None]
        present = np.isin(ids,bank)
        assert not hit[~present].any()
        rows.append(dict(ids=ids,choice=picks,gap=gap,present=present,hit=hit,q=d['q'],y=d['y'],
                         records=d['x'][picks],cosine=cosine(d['key'][picks],d['v']),
                         recent=d['ref']['Recent'],both=z['Recomputed-Shared'],scores=z['scores']))
    a = {k:np.concatenate([row[k] for row in rows]) for k in rows[0]}
    ix = np.lexsort((a['ids'],~a['present'])).reshape(2,3072)
    eq(a['ids'][ix],np.tile(np.arange(3072),(2,1)))
    assert a['present'][ix[0]].all() and not a['present'][ix[1]].any()
    for k in ('q','y','recent'):
        eq(a[k][ix[0]],a[k][ix[1]])
    assert a['hit'][:,1].sum()>0
    return a


def evaluation(paths):
    a,full = previous.panel(paths)
    a['scores'] = np.vstack([archive(paths[565],str(i),'Mix_scores')['Mix_scores'] for i in (0,1)])
    anchor = archive(paths[573],'trace')
    for key in ('choice','gap','pairs','hit','cosine'):
        eq(a[key],anchor[key])
    close(a['both'],anchor['Both_cost'])
    return a,full,anchor


def setup(root):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.mha.set_fastpath_enabled(False)
    torch.cuda.set_per_process_memory_fraction(.28)
    cfg,paths = bind(root)
    cfg.update(device=torch.cuda.get_device_name(),torch=str(torch.__version__),
               numpy=np.__version__,separate=separation(paths))
    assert '4090' in cfg['device']
    lm = reader(paths[258])
    head = start()
    head.load_state_dict(torch.load(paths[524]/'Utility.pt',map_location='cpu',weights_only=True))
    head.eval().requires_grad_(False)
    with np.load(paths[524]/'training.npz') as p:
        models = (lm,(p['mean'],p['scale'],None,head,None))
    assert cfg['frozen']==previous.frozen(models)
    return cfg,models,training(paths),*evaluation(paths)
