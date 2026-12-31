"""F514. One selected virtual distance on the other F511 panel."""
from pathlib import Path
import sys
import numpy as np
import torch
import recsa_fixedage as old
from recsa_virtual import strict,run,place
from subword_common import HERE,load,digest,write,observations,vector

SPEC = HERE.parent/'tasks/00502-recsa-confirmage.json'
MODULES = old.MODULES+['recsa_confirmage','test_recsa_confirmage','audit514']
eq = np.testing.assert_array_equal


def interval(x):
    draw = np.random.default_rng(5141).integers(len(x),size=(5000,len(x)))
    return [int(x.sum()),*np.quantile(x[draw].sum(1),[.025,.975]).tolist()]


def decision(gain,wrong,older,kept,total):
    if min(gain[0],wrong[0])<30 or older[0]<=0 or kept*5<total*4:
        return 'negative'
    return 'success' if min(gain[1],wrong[1],older[1])>0 else 'inconclusive'


def report(a):
    wins,rows,change = {},{},{}
    for key in ('Age4','TrueNear','True256','True128','Wrong128'):
        z = a[key+'_scores']
        wins[key] = strict(z)
        first = a[key+'_first']==a['tgt']
        row = rows[key] = dict(pairs=int(wins[key].sum()),first=int(first.sum()),both=int(first.all(1).sum()))
        if key!='Age4':
            weights = a[key+'_attention']
            focus = np.take_along_axis(weights,a['cue'][:,None,None,None,None]%8,axis=-1)
            row['peak'] = float(focus.max((2,3,4)).mean())
            row['kept'] = int((wins[key]*wins['TrueNear']).sum())
    for base in ('Age4','TrueNear','True256','Wrong128'):
        change[base] = interval(wins['True128']-wins[base])
    verdict = decision(change['Age4'],change['Wrong128'],change['True256'],
                       rows['True128']['kept'],rows['TrueNear']['pairs'])
    return dict(rows=rows,change=change,decision=verdict)


def sources(args):
    path = args[-1]
    cfg,model,seq,panels = old.sources(args[:-1])
    prev = load(path/'setup.json')
    assert all(prev[k]==x for k,x in cfg.items())
    s = load(path/'verified.json')
    assert s==load(path/'scores.json') and s['setup']==digest(path/'setup.json')
    assert s['raw']==digest(path/'outputs.npz') and prev['controls']==digest(path/'controls.npz')
    cfg['f511'] = digest(path/'verified.json')
    cfg['fixed_spec'] = cfg['spec_sha256']
    cfg['spec_sha256'] = digest(SPEC)
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in MODULES})
    x,a = panels['other']
    with np.load(path/'outputs.npz') as saved:
        eq(np.sort(np.r_[saved['original_chosen'],a['chosen']]),np.arange(512))
        assert not any(k.startswith('other_True128') for k in saved.files)
        for key,value in a.items():
            eq(saved['other_'+key],value)
        for key in saved.files:
            if key.startswith(('other_Age4_','other_TrueNear_','other_True256_')):
                a[key[6:]] = saved[key]
    assert len(x)==384 and strict(a['True256_scores']).sum()==153 and strict(a['TrueNear_scores']).sum()==238
    return cfg,model,seq,x,a


def replay(model,x,a):
    ref = dict(a)
    for name,age in [('TrueNear',0),('True256',256)]:
        run(model,x,ref,name,age)
        for field in ('scores','first','attention'):
            key = name+'_'+field
            eq(ref[key],a[key],strict=True)


@torch.no_grad()
def main(mode,out,*args):
    torch.set_float32_matmul_precision('highest')
    cfg,model,seq,x,a = sources(args)
    out.mkdir(exist_ok=True,parents=True)
    path = out/'setup.json'
    frozen = vector(model)
    if mode=='preflight':
        from test_recsa_confirmage import fixtures
        fixtures()
        tokens = seq[:32768].view(2,-1)
        pos = torch.tensor([15931,16382],device='cuda')
        cue = torch.tensor([313,609],device='cuda')
        suffix = torch.arange(16384,device='cuda')[None]>pos[:,None]
        changed = torch.where(suffix,(tokens+217)%10000,tokens)
        with place(pos,128):
            for key in ('TrueNear','WrongNear'):
                ref = old.prior.e.forward(model,tokens,pos,cue,key)
                alt = old.prior.e.forward(model,changed,pos,cue,key)
                assert all(torch.equal(u,w) for u,w in zip(ref,alt,strict=True))
        replay(model,x,a)
        assert torch.equal(frozen,vector(model))
        cfg['observations'] = observations(SPEC,dict(prior=(0,4),panel=(0,384),replay=(0,384),
                                                    placement=(0,2),decisions=(0,5)))
        write(path,cfg)
        print('Confirmed all 384 assignments and original-distance and age-256 forecasts')
        return
    checked = load(path)
    assert all(checked[k]==xv for k,xv in cfg.items()) and not any(z['value'] for z in checked['observations'])
    if mode=='verify':
        replay(model,x,a)
    for key in ('True128','Wrong128'):
        run(model,x,a,key,128,key=='Wrong128')
    assert torch.equal(frozen,vector(model))
    result = report(a)
    file = out/'outputs.npz'
    if mode=='run':
        with file.open('xb') as f:
            np.savez(f,**a)
    else:
        with np.load(file) as saved:
            assert set(saved.files)==set(a)
            for k,z in a.items():
                eq(z,saved[k],strict=True)
    write(out/('scores.json' if mode=='run' else 'verified.json'),
          dict(**result,setup=digest(path),raw=digest(file)))
    print(result['decision'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
