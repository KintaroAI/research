"""F562. Load only the observable rows, letter rules and F550 lexical results."""
import platform

import numpy as np
import torch

import recsa_fastpost_data as prior
from recsa_livepost_index import CPP
from subword_common import HERE,digest,load

PIN='7786de409add230197420b194b5ac149422e34041fa554d4db656ca7cf4aaf11'
SPEC=HERE.parent/'tasks/00550-recsa-livepost.json'
MODULES=('recsa_livepost','recsa_livepost_bench','recsa_livepost_data','recsa_livepost_index',
         'test_recsa_livepost','audit562')


def bind(root):
    cfg,paths=prior.bind(root)
    p=paths[550]=root/'exp_00550/001_fastpost'
    assert digest(p/'verified.json')==PIN
    report=load(p/'verified.json')
    assert report==load(p/'scores.json') and report['setup']==digest(p/'setup.json')
    assert report['decision']=='success' and digest(p/'timings.json')==report['time_sha']
    setup=load(p/'setup.json')
    assert setup['cpp']==cfg['cpp']
    for k,v in setup['code'].items():
        assert digest(HERE/(k+'.py'))==v
        cfg['code'][k]=v
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in MODULES})
    cfg['archives']['550']=PIN
    cfg.update(spec_sha256=digest(SPEC),live=digest(CPP),device='CPU',
               python=platform.python_version(),numpy=np.__version__,torch=str(torch.__version__))
    return cfg,paths


def banks(paths):
    flags=torch.load(paths[370]/'Random-4096.pt',map_location='cpu',weights_only=True)['letters'].numpy()
    assert flags.shape==(10000,) and flags.dtype==np.bool_
    for name in ('478','542'):
        for b,row in enumerate(prior.panel(paths,name)):
            tag=name+str(b)
            x,q=row['x'],row['q']
            assert x.shape==(49152,128) and q.shape==(3072,96)
            assert x.dtype==q.dtype==np.uint16 and max(x.max(),q.max())<10000
            known=prior.archive(paths[550],tag)
            for k,a in row['known'].items():
                np.testing.assert_array_equal(a,known[k][:,:a.shape[1]])
            yield tag,(x,q,flags,known)
