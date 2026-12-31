"""F509. Replace only the earlier summary groups of a frozen reader."""
from pathlib import Path
import sys
import numpy as np
import torch
import recsa_aging as old
import recsa_banks as b
from subword_common import HERE,load,digest,write,observations,vector

SPEC = HERE.parent/'tasks/00497-recsa-donor.json'
MODULES = old.MODULES+['recsa_banks','recsa_donor','test_recsa_donor','audit509']
eq = np.testing.assert_array_equal


def sources(args):
    path = args[-1]
    setup,seq,_,model,_ = old.sources(args[:-1])
    prev = load(path/'setup.json')
    assert all(prev[k]==v for k,v in setup.items())
    parent = load(path/'verified.json')
    assert parent==load(path/'scores.json') and parent['setup']==digest(path/'setup.json')
    assert parent['raw']==digest(path/'outputs.npz')
    setup['f506'] = digest(path/'verified.json')
    setup['aging_spec'] = setup['spec_sha256']
    setup['spec_sha256'] = digest(SPEC)
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    setup['code'].update({k:digest(HERE/(k+'.py')) for k in MODULES})
    a = dict(ends=b.WINDOWS,donor=b.DONORS,target=seq.cpu().numpy()[b.WINDOWS[:,None]+np.arange(-511,1)])
    ref = np.load(path/'outputs.npz')
    eq(a['target'][3::4],ref['16384target'])
    return setup,a,seq,model,ref


def record(raw,arm,h,i,z,y):
    score,choice = b.forecast(z,y)
    key = arm+str(h)
    raw[key+'bits'][i] = score.numpy()
    raw[key+'choice'][i] = choice.cpu().numpy()


def experiment(a,seq,model,ref,cases,donor):
    for h in (1,4):
        for mode in b.MODES:
            a[mode+str(h)+'bits'] = np.full((112,512),np.nan)
            a[mode+str(h)+'choice'] = np.full((112,512),-1,dtype='i2')
        for count,i in enumerate(cases):
            both = [i,int(b.DONORS[i])]
            records = [b.inputs(seq,int(b.WINDOWS[j]),b.N) for j in both]
            banks = []
            for j,(x,y) in zip(both,records,strict=True):
                record(a,'Local',h,j,b.base.forward(model,x,'Local'+str(h)),y)
                z,bank,_ = b.forward(model,x,h)
                record(a,'Age',h,j,z,y)
                banks.append(bank)
            if donor:
                for j,(x,y),bank in zip(both,records,banks[::-1],strict=True):
                    record(a,'Donor',h,j,b.forward(model,x,h,bank)[0],y)
            if count%14==13:
                print('Width',h,'paired histories',count+1,flush=True)
        for kind in ('Local','Age'):
            for field in ('bits','choice'):
                eq(a[kind+str(h)+field][3::4],ref[kind+str(h)+'16384'+field])


def check(seq,model):
    from test_recsa_donor import fixtures
    fixtures()
    x,y = [b.inputs(seq,int(b.WINDOWS[i]),b.N)[0] for i in (0,56)]
    x2,y2 = x.clone(),y.clone()
    x2[:,16001:] = (x2[:,16001:]+199)%10000
    y2[:,16001:] = (y2[:,16001:]+391)%10000
    for h in (1,4):
        z,bank,states = b.forward(model,x,h,check=True)
        assert torch.equal(z,b.base.forward(model,x,'Age'+str(h)))
        same,_,twin = b.forward(model,x,h,bank,True)
        assert torch.equal(z,same) and all(torch.equal(i,j) for i,j in zip(states,twin,strict=True))
        _,older,_ = b.forward(model,y,h)
        frozen = [(k.clone(),v.clone()) for k,v in older]
        z,_,states = b.forward(model,x,h,older,True)
        assert all(torch.equal(a,c) and torch.equal(v,w)
                   for (a,v),(c,w) in zip(frozen,older,strict=True))
        _,altered,_ = b.forward(model,y2,h)
        for stream,source in ((x2,older),(x,altered)):
            changed,_,other = b.forward(model,stream,h,source,True)
            assert torch.equal(z[:,:129],changed[:,:129])
            assert all(torch.equal(c[:,:16001],v[:,:16001]) for c,v in zip(states,other,strict=True))
        assert not torch.equal(z,same)


@torch.no_grad()
def main(mode,out,*args):
    torch.set_float32_matmul_precision('highest')
    setup,a,seq,model,ref = sources(args)
    out.mkdir(exist_ok=True,parents=True)
    path = out/'setup.json'
    if mode=='preflight':
        check(seq,model)
        experiment(a,seq,model,ref,range(3,56,4),False)
        setup['observations'] = observations(SPEC,dict(archives=(0,2),originals=(0,28),channels=(0,4),
                                                       targets=(0,112),margins=(0,5)))
        write(path,setup)
        print('Original prices and choices, self replay, isolated source and donor assignments passed')
        return
    prev = load(path)
    assert all(prev[k]==v for k,v in setup.items()) and not any(o['value'] for o in prev['observations'])
    frozen = vector(model)
    experiment(a,seq,model,ref,range(56) if mode=='run' else range(55,-1,-1),True)
    assert all(np.isfinite(v).all() and v.min()>=0 for v in a.values())
    assert torch.equal(frozen,vector(model))
    file = out/'outputs.npz'
    if mode=='run':
        with file.open('xb') as f:
            np.savez(f,**a)
    else:
        with np.load(file) as saved:
            assert set(saved.files)==set(a)
            for k,v in a.items():
                eq(v,saved[k],strict=True)
    r = b.results(a)
    write(out/('scores.json' if mode=='run' else 'verified.json'),
          dict(results=r,setup=digest(path),raw=digest(file)))
    for h in r:
        print(h,r[h]['New']['decision'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
