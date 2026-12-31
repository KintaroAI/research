"""F504. Charge each reader its actual opening budget, report matched retention."""
from pathlib import Path
import sys
import numpy as np
import torch
import recsa_swap as prior
import recsa_reserve as r
from subword_common import HERE,digest,load,write,observations,vector

SPEC = HERE.parent/'tasks/00492-recsa-nearest.json'
MODULES = prior.MODULES+['recsa_reserve','recsa_nearest','test_recsa_nearest','audit504']
eq = np.testing.assert_array_equal


def sources(args):
    f499 = args[-1]
    # Replay the same F499 dependencies before binding this plan and its code.
    setup,raw,val,rows,base,_,_ = prior.sources(args[:-1])
    prev = load(f499/'setup.json')
    assert all(prev[k]==v for k,v in setup.items())
    result = load(f499/'verified.json')
    assert result==load(f499/'scores.json') and result['setup']==digest(f499/'setup.json')
    assert result['raw']==digest(f499/'outputs.npz')
    setup['f499'] = digest(f499/'verified.json')
    setup['parent_spec'] = setup['spec_sha256']
    setup['spec_sha256'] = digest(SPEC)
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    setup['code'].update({k:digest(HERE/(k+'.py')) for k in MODULES})
    with np.load(f499/'outputs.npz') as saved:
        for key,value in raw.items():
            eq(value,saved[key])
        for k in saved.files:
            if k.startswith('Full_'):
                raw[k] = saved[k]
        ref = {k:saved['AbsoluteCount_'+k] for k in ['scores','bits','work','choice','first']}
    assert r.won(raw['Full_scores']).sum()==78
    return setup,raw,val,rows,base,ref


def measure(model,rows,raw,name):
    price = []
    for i,row in enumerate(rows):
        z,w,_ = r.forward(model,row[None,:-1],name,record=i==0)
        if w is not None:
            raw[name+'_work'] = w
        price.append(prior.replay.p.price(z[0],row[1:]))
    for field in ['bits','choice']:
        raw[name+'_'+field] = np.stack([x[field] for x in price])
    x = torch.as_tensor(raw['prompts'].astype('i8').reshape(256,4096),device='cuda')
    q = torch.as_tensor(raw['q'].repeat(2),device='cuda')
    tgt = torch.as_tensor(raw['tgt'].repeat(2,axis=0),device='cuda')
    scores,first,indices = [],[],[]
    for i in range(0,256,4):
        sl = slice(i,i+4)
        z,_,heads = r.forward(model,x[sl],name,q[sl])
        scores.append(z.double().log_softmax(-1).gather(-1,tgt[sl])/np.log(2))
        first.append(z.argmax(-1))
        indices.append(heads)
    raw[name+'_scores'] = torch.cat(scores).cpu().numpy().reshape(128,2,2)
    raw[name+'_first'] = torch.cat(first).cpu().numpy().reshape(128,2).astype('i2')
    raw[name+'_leaves'] = torch.cat(indices).cpu().numpy().reshape(128,2,4,4,-1)
    assert np.isfinite(raw[name+'_scores']).all()
    print(name,raw[name+'_bits'].mean(),r.won(raw[name+'_scores']).sum(),flush=True)


def checks(model,val):
    from test_recsa_nearest import fixtures
    fixtures()
    x = val[:1,:-1]
    y = x.clone()
    y[:,3053:] = (y[:,3053:]+901)%10000
    work = {}
    for name,(width,_) in r.RULES.items():
        a,w,_ = r.forward(model,x,name,record=True,check=True)
        b,_,_ = r.forward(model,y,name)
        assert torch.equal(a[:,:3053],b[:,:3053]) and not torch.equal(a[:,3053:],b[:,3053:])
        eq(work.setdefault(width,w),w)
        assert np.all(w[:,-1,:,0].sum(-1)==64+width*16)


@torch.no_grad()
def main(mode,out,*args):
    torch.set_float32_matmul_precision('highest')
    assert not torch.backends.cuda.matmul.allow_tf32
    setup,raw,val,rows,model,ref = sources(args)
    out.mkdir(exist_ok=True,parents=True)
    path = out/'setup.json'
    frozen = vector(model)
    if mode=='preflight':
        checks(model,val)
        measure(model,rows,raw,'Search8')
        for k,v in ref.items():
            eq(v,raw['Search8_'+k],strict=True)
        with (out/'control.npz').open('xb') as f:
            np.savez(f,leaves=raw['Search8_leaves'])
        setup['leaves'] = digest(out/'control.npz')
        setup['observations'] = observations(SPEC,dict(archives=(0,3),control=(0,128),
                                                       ranking=(0,6),causal=(0,6),gates=(0,5)))
        write(path,setup)
        print('Reproduced all AbsoluteCount prices and decisions')
        return
    prev = load(path)
    assert all(prev[k]==v for k,v in setup.items()) and not any(o['value'] for o in prev['observations'])
    assert prev['leaves']==digest(out/'control.npz')
    raw['Search8_leaves'] = np.load(out/'control.npz')['leaves']
    raw.update({'Search8_'+k:v for k,v in ref.items()})
    if mode=='verify':
        measure(model,rows,raw,'Search8')
        eq(raw['Search8_leaves'],np.load(out/'control.npz')['leaves'])
        for k,v in ref.items():
            eq(v,raw['Search8_'+k],strict=True)
    for name in list(r.RULES)[1:]:
        measure(model,rows,raw,name)
    assert torch.equal(vector(model),frozen)
    file = out/'outputs.npz'
    if mode=='run':
        with file.open('xb') as f:
            np.savez(f,**raw)
    else:
        with np.load(file) as saved:
            assert set(saved.files)==set(raw)
            for k,v in raw.items():
                eq(v,saved[k],strict=True)
    result = r.metrics(raw)
    write(out/('scores.json' if mode=='run' else 'verified.json'),
          dict(**result,setup=digest(path),raw=digest(file)))
    print(result['primary'],result['wide'],result['replacement'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
