"""F511. Confirm a fixed virtual address on two non-overlapping panels."""
from pathlib import Path
import sys
import numpy as np
import torch
import recsa_reopen as prior
import recsa_virtual as v
from subword_common import HERE,load,digest,write,observations,vector

SPEC = HERE.parent/'tasks/00499-recsa-fixedage.json'
MODULES = prior.MODULES+['audit510_order','recsa_virtual','recsa_fixedage','test_recsa_fixedage','audit511']
AGES = {'original':v.AGES,'other':(256,)}
eq = np.testing.assert_array_equal


def panel(data,pieces):
    x,q,cue = prior.old.prompt.extend(data,16384,True)
    n = len(q)
    eq(x[:,0]!=x[:,1],np.arange(16384)==cue[:,None])
    src = x[np.arange(n),:,cue]
    for left,right in zip(src.ravel(),data['tgt'].ravel(),strict=True):
        assert pieces[left] and pieces[left]==pieces[right]
    assert np.all(cue<data['insert']) and np.all(data['insert']<=q-15360)
    a = dict(q=q,cue=cue,cue_ids=src,chosen=data['chosen'],insert=data['insert'],tgt=data['tgt'])
    blocks = prior.e.age.layout(16384,4)[q//128]
    slot = blocks[np.arange(n),cue//512]
    eq(slot[:,0],cue//512*512)
    assert np.all(slot[:,1]==512) and np.all(cue//512<16)
    for side in ('True','Wrong'):
        start,dst = prior.e.places(cue,side+'Near')
        assert np.all(start+7<q) and np.all(start//512==cue//512) and np.all(dst+7<q)
        a[side+'_source'] = start
        for age in v.AGES:
            with v.place(q,age):
                pos,virt = prior.e.places(cue,side+'Near')
            eq(pos,start)
            eq(virt,q-age)
            assert np.all(virt+7<q) and np.all(virt>=0)
    return x,a


def sources(args):
    f510,f452,f494 = args[-3:]
    cfg,seq,data,model,raw = prior.sources(args[:-3])
    prev = load(f510/'setup.json')
    assert all(prev[k]==x for k,x in cfg.items())
    for num,path in [(510,f510),(452,f452),(494,f494)]:
        result = load(path/'verified.json')
        assert result==load(path/'scores.json') and result['setup']==digest(path/'setup.json')
        assert result['raw']==digest(path/'outputs.npz')
        cfg['f'+str(num)] = digest(path/'verified.json')
    cfg['reopen_spec'] = cfg['spec_sha256']
    cfg['spec_sha256'] = digest(SPEC)
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in MODULES})
    pieces = [bytes.fromhex(v).removeprefix(b' ') for v in load(args[0]/'pieces.json')]
    original = panel(data,pieces)
    eq(prior.addresses(raw,data),original[0])
    with np.load(f510/'outputs.npz') as prev:
        for key,val in raw.items():
            eq(val,prev[key])
    with np.load(f452/'outputs.npz') as source:
        other = panel({k:source[k] for k in ('ids','q','cue','chosen','insert','tgt','text')},pieces)
    assigned = other[1]
    eq(assigned['chosen'],np.setdiff1d(np.arange(512),data['chosen']))
    with np.load(f494/'outputs.npz') as prev:
        eq(assigned['chosen'],prev['chosen'])
        eq(assigned['q'],prev['Gap_q']+12288)
        for k in ('cue','tgt'):
            eq(assigned[k],prev['Gap_'+k])
    return cfg,model,seq,dict(original=original,other=other)


def checks(model,seq):
    from test_recsa_fixedage import fixtures
    fixtures()
    x = seq[:32768].view(2,-1)
    pos = torch.tensor([15931,16382],device='cuda')
    cue = torch.tensor([313,609],device='cuda')
    future = torch.arange(16384,device='cuda')[None]>pos[:,None]
    y = torch.where(future,(x+217)%10000,x)
    for age in v.AGES:
        with v.place(pos,age):
            for key in ('TrueNear','WrongNear'):
                a = prior.e.forward(model,x,pos,cue,key)
                b = prior.e.forward(model,y,pos,cue,key)
                assert all(torch.equal(u,w) for u,w in zip(a,b,strict=True))


def references(out,panels,model,f510,mode):
    file = out/'controls.npz'
    if mode=='run':
        with np.load(file) as saved:
            for name,(_,a) in panels.items():
                for key in saved.files:
                    if key.startswith(name+'_'):
                        a[key[len(name)+1:]] = saved[key]
        return
    controls = {}
    for name,(x,a) in panels.items():
        free = v.run(model,x,a,'Age4')
        known = v.run(model,x,a,'TrueNear')
        control = {k:z for k,z in a.items() if k.startswith(('Age4_','TrueNear_'))}
        if name=='original':
            with np.load(f510/'outputs.npz') as prior_data:
                for k,z in control.items():
                    eq(z,prior_data[k],strict=True)
            assert known==70 and free==0
        else:
            assert known>=120 and known-free>=90
        controls.update({name+'_'+k:z for k,z in control.items()})
    if mode=='preflight':
        with file.open('xb') as f:
            np.savez(f,**controls)
    else:
        with np.load(file) as saved:
            for key,value in controls.items():
                eq(value,saved[key],strict=True)


@torch.no_grad()
def main(mode,out,*args):
    torch.set_float32_matmul_precision('highest')
    setup,model,seq,panels = sources(args)
    out.mkdir(exist_ok=True,parents=True)
    path = out/'setup.json'
    frozen = vector(model)
    if mode=='preflight':
        checks(model,seq)
        references(out,panels,model,args[-3],mode)
        assert torch.equal(frozen,vector(model))
        setup['controls'] = digest(out/'controls.npz')
        setup['observations'] = observations(SPEC,dict(prior=(0,4),panel=(0,512),original=(0,128),
                                            confirmation=(0,384),phase=(0,4),verdict=(0,5)))
        write(path,setup)
        print('Both panels, inherited evidence, phases and controls passed')
        return
    checked = load(path)
    assert checked['controls']==digest(out/'controls.npz')
    assert all(checked[k]==x for k,x in setup.items()) and not any(z['value'] for z in checked['observations'])
    references(out,panels,model,args[-3],mode)
    raw,report = {},{}
    for name,(x,a) in panels.items():
        for age in AGES[name]:
            for side in ('True','Wrong'):
                v.run(model,x,a,side+str(age),age,side=='Wrong')
        raw.update({name+'_'+k:z for k,z in a.items()})
        report[name] = v.report(a,AGES[name])
        print(name,report[name]['decision'],flush=True)
    assert torch.equal(frozen,vector(model))
    file = out/'outputs.npz'
    if mode=='run':
        with file.open('xb') as f:
            np.savez(f,**raw)
    else:
        with np.load(file) as saved:
            assert set(saved.files)==set(raw)
            for k,z in raw.items():
                eq(z,saved[k],strict=True)
    passed = all(z=='success' for panel in report.values() for z in panel['decision']['256'].values())
    write(out/('scores.json' if mode=='run' else 'verified.json'),
          dict(**report,setup=digest(path),raw=digest(file),confirmed=passed))


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
