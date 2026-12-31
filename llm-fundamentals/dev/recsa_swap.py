"""F499. Price actual RecSA substitutions inside the F496 frozen reader."""
from pathlib import Path
import sys
import numpy as np
import torch

import recsa_layerwise as old
import recsa_variant as v
import subword_replay as replay
from subword_common import HERE,load,digest,write,observations,vector

SPEC = HERE.parent/'tasks/00487-recsa-swap.json'
MODULES = list(dict.fromkeys(old.MODULES+replay.MODULES+
                            ['recsa_variant','recsa_swap','test_recsa_swap','audit499']))
eq = np.testing.assert_array_equal


def sources(args):
    f431,f433,f435,f496 = args[-4:]
    setup,panel,models = old.fast.base.sources(SPEC,MODULES,*args[:-4])
    old.length.archives(setup,f431,f433)
    idx,batch,rate = old.train.batches(args[0])
    old.controls(setup,f435,idx,rate)
    del batch
    prev = load(f496/'setup.json')
    r = load(f496/'verified.json')
    assert r==load(f496/'scores.json') and r['setup']==digest(f496/'setup.json')
    assert all(setup['code'][k]==vv for k,vv in prev['code'].items())
    assert all(setup[k]==prev[k] for k in ('f257','f435'))
    assert digest(f496/'outputs.npz')==r['raw']
    setup['f496'] = digest(f496/'verified.json')
    _,base,validation,rows = replay.inputs(args[0],f435)
    path = old.train.savepoint(f435,'LearnedLong',16384)
    assert digest(path)==load(f435/'verified.json')['LearnedLong']['states'][-1]
    adapted = old.fit.ev.load_reader(path)
    adapted.rot = base.rot
    data = old.prompt.make(panel,args[0])
    x,q,cue = old.prompt.extend(data,4096,False)
    with np.load(f431/'predictions.npz') as prior:
        eq(q,prior['Lead4096_Dense_q'])
        eq(cue,prior['Lead4096_Dense_cue'])
        for field in ('tgt','chosen'):
            eq(data[field],prior[field])
    eq((x[:,0]!=x[:,1]).argmax(-1),cue)
    assert np.all((x[:,0]!=x[:,1]).sum(-1)==1) and np.all(cue<q)
    raw = dict(q=q,cue=cue,tgt=data['tgt'],chosen=data['chosen'],
               target=rows[:,1:].cpu().numpy(),prompts=x.astype('i2'))
    return setup,raw,validation,rows,base,adapted,models['Learned'][1]


def measure(raw,rows,model,pools,arm):
    cost,choice = [],[]
    for i,row in enumerate(rows):
        z,w = v.logits(model,row[None,:-1],arm,pools,record=i==0)
        if w is not None:
            raw[arm+'_work'] = w
        p = replay.p.price(z[0],row[1:])
        cost.append(p['bits'])
        choice.append(p['choice'])
    raw[arm+'_bits'],raw[arm+'_choice'] = np.stack(cost),np.stack(choice)
    print(arm,'cost',float(np.mean(cost)),flush=True)
    x = torch.as_tensor(raw['prompts'].astype('i8').reshape(-1,4096),device='cuda')
    positions = torch.tensor(raw['q'].repeat(2),device='cuda')
    ends = torch.tensor(raw['tgt'].repeat(2,axis=0),device='cuda')
    score,first = [],[]
    for part in range(0,len(x),4):
        sl = slice(part,part+4)
        z,_ = v.logits(model,x[sl],arm,pools,positions[sl])
        score.append(z.double().log_softmax(-1).gather(-1,ends[sl])/np.log(2))
        first.append(z.argmax(-1))
    raw[arm+'_scores'] = torch.cat(score).reshape(128,2,2).cpu().numpy()
    raw[arm+'_first'] = torch.cat(first).reshape(128,2).cpu().numpy().astype('i2')
    wins = int(v.won(raw[arm+'_scores']).sum())
    print(arm,'wins',wins,flush=True)
    return wins


@torch.no_grad()
def main(mode,out,*args):
    torch.set_float32_matmul_precision('highest')
    assert not torch.backends.cuda.matmul.allow_tf32
    setup,raw,validation,rows,base,adapted,pools = sources(args)
    out.mkdir(exist_ok=True,parents=True)
    path = out/'setup.json'
    original = [vector(m) for m in (base,adapted,pools)]
    wins = measure(raw,rows,base,pools,'Full')
    assert wins>=64
    with np.load(args[-1]/'outputs.npz') as reference:
        for k in ('Full_bits','Full_choice','target'):
            eq(raw[k],reference[k])
    if mode=='preflight':
        from test_recsa_swap import fixtures
        fixtures()
        x = validation[:1,:-1]
        y = x.clone()
        y[:,3053:] = (y[:,3053:]+901)%10000
        for arm in v.VARIANTS:
            model = adapted if arm=='Adapted' else base
            z,_ = v.logits(model,x,arm,pools,check=True)
            alt,_ = v.logits(model,y,arm,pools)
            assert torch.equal(z[:,:3053],alt[:,:3053]) and not torch.equal(z[:,3053:],alt[:,3053:])
        setup['observations'] = observations(SPEC,dict(archives=(0,4),anchors=(0,128),operator=(0,2),
                                                    causal=(0,6),partition=(0,4),outcomes=(0,6)))
        setup['wins'] = wins
        write(path,setup)
        print('F496 and F431 controls, causality, coverage and scoring passed')
        return
    prev = load(path)
    assert all(prev[k]==val for k,val in setup.items()) and prev['wins']==wins
    assert not any(row['value'] for row in prev['observations'])
    for arm in v.VARIANTS:
        measure(raw,rows,adapted if arm=='Adapted' else base,pools,arm)
        eq(raw[arm+'_work'],raw['Rank_work'])
    assert all(torch.equal(vector(m),ref) for m,ref in zip((base,adapted,pools),original,strict=True))
    file = out/'outputs.npz'
    if mode=='run':
        with file.open('xb') as f:
            np.savez(f,**raw)
    else:
        with np.load(file) as prior:
            assert set(raw)==set(prior.files)
            for k,val in raw.items():
                eq(val,prior[k],strict=True)
    result = v.report(raw)
    write(out/('scores.json' if mode=='run' else 'verified.json'),
          dict(**result,setup=digest(path),raw=digest(file)))
    print(result['primary'],result['replacement'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
