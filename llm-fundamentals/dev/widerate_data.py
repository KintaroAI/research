"""F312. Bind physical upstream files. No checkpoints or neural code are loaded."""
from pathlib import Path

import numpy as np

from audit257 import digest, load

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00300-subword-widerate.json'
MODULES = ('audit257','keyrate_codec','breadth_probe','widerate_data',
           'subword_widerate','test_subword_widerate','audit312')
MODELS = ('Adjacent','Protected','Next','Synopsis','Both')
FIT = ('Next','Synopsis')
RATES = (3,12,48)
DIMS = (48,2,8)
PANELS = ('intact','neutral')
PRIMARY = ('Synopsis','Fit48')


def channels(name):
    return [(method,b) for method in (('Sketch','Fit') if name in FIT else ('Sketch',))
            for b in RATES]


def dictionary(name,width):
    assert name in FIT and width in RATES
    return f'{name}-Fit{8*width}-dict.f16'


def bind(f286,f310):
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    code = {k:digest(HERE/(k+'.py')) for k in MODULES}
    cfg = dict(spec_sha256=digest(SPEC),code=code,numpy=np.__version__,files={})
    prior = {}
    for n,p in [(286,f286),(310,f310)]:
        ref = load(p/'verified.json')
        assert ref==load(p/'scores.json') and ref['setup']==digest(p/'setup.json')
        setup = prior[n] = load(p/'setup.json')
        cfg['f'+str(n)] = digest(p/'verified.json')
        if n==286:
            assert setup['code']['keyrate_codec']==code['keyrate_codec']
            names = ['Gaussian.f32']+[dictionary(k,b) for k in FIT for b in RATES]
            files = {k:ref['raw'][k] for k in names}
        else:
            assert setup['code']['breadth_probe']==code['breadth_probe']
            assert all(len(setup['models'][k])==2 for k in MODELS)
            files = {k+'.npz':ref['raw'][k] for k in (*MODELS,'edits')}
        for name,expected in files.items():
            assert expected==digest(p/name),name
            cfg['files'][name] = expected
    for key in ('f257','f263','f284'):
        assert prior[310][key]==prior[286][key]
    cfg['f284'] = prior[310]['f284']
    cfg['devices'] = [prior[k]['device'] for k in (286,310)]
    return cfg


def projection(f286):
    x = np.fromfile(f286/'Gaussian.f32',dtype='<f4').reshape(512,384)
    assert np.isfinite(x).all()
    return x


def book(f286,name,width):
    m = width*2//3
    x = np.fromfile(f286/dictionary(name,width),dtype='<f2').reshape(m,4096,512//m)
    assert np.isfinite(x).all()
    return x


def panel(f310):
    """Original IDs are available only for eligibility and verifying external readouts."""
    with np.load(f310/'edits.npz') as f:
        ids,pos = f['ids'],f['pos']
    assert ids.shape==(9,*DIMS,16) and ids.dtype.kind in 'ui' and pos.shape==DIMS
    x,neutral = ids[:2]
    assert x.min()>=0 and x.max()<10000
    assert np.array_equal(x!=neutral,pos[...,None]==np.arange(16))
    assert np.all(pos==pos[:,:,:1]) and set(np.unique(pos))=={4,11}
    assert (pos[:,0]+pos[:,1]==15).all()
    assert all(len(np.unique(pos[j::2,0]))==1 for j in (0,1))
    assert pos[0,0,0]!=pos[1,0,0]
    words = np.take_along_axis(x,pos[...,None],3)[...,0]
    assert len(np.unique(words))==32 and len(np.unique(neutral[neutral!=x]))==1
    assert neutral[neutral!=x][0] not in words
    assert (words[:,0]!=words[:,1]).all()
    for j in (0,1):
        for k in range(8):
            rows = words[j::2,:,k]
            assert len(np.unique(rows))==4
            unique,count = np.unique(rows,axis=0,return_counts=True)
            assert len(unique)==12 and (count==2).all()
    return x


def reference(f310,name):
    with np.load(f310/(name+'.npz')) as f:
        wire,center,decoded,score = (f[k] for k in ('wire','center','decoded','sim'))
    assert wire.shape==(9*768,1024) and wire.dtype==np.uint8
    assert center.shape==(512,) and center.dtype==np.float64 and np.isfinite(center).all()
    assert score.shape==(9,*DIMS,8) and np.isfinite(score[:2]).all()
    assert decoded.shape==(*DIMS,16) and decoded.dtype.kind in 'ui'
    assert decoded.min()>=0 and decoded.max()<10000
    return wire[:1536].copy(),center,decoded,score[:2].copy()
