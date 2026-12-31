"""F508. Confirm frozen tree width and compare with time-only opening."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch
import recsa_nearest as earlier
import recsa_widthscore as price
from recsa_reserve import forward,RULES
from subword_common import HERE,load,write,digest,observations,vector,stream

SPEC = HERE.parent/'tasks/00496-recsa-width.json'
MODULES = earlier.MODULES+['recsa_widthscore','recsa_width','test_recsa_width','audit508']
eq = np.testing.assert_array_equal


def sources(args):
    f452,f498,f504 = args[-3:]
    setup,previous,_,_,model,_ = earlier.sources(args[:-3])
    parent = load(f504/'setup.json')
    assert all(parent[k]==v for k,v in setup.items())
    for n,path,file in [(452,f452,'outputs'),(498,f498,'report'),(504,f504,'outputs')]:
        r = load(path/'verified.json')
        assert r==load(path/'scores.json') and r['setup']==digest(path/'setup.json')
        obj = r['raw']['report'] if n==498 else r['raw']
        assert digest(path/(file+'.npz'))==obj
        assert all(digest(HERE/(k+'.py'))==v for k,v in load(path/'setup.json')['code'].items())
        setup['f'+str(n)] = digest(path/'verified.json')
    setup['prior_spec'] = setup['spec_sha256']
    setup['spec_sha256'] = digest(SPEC)
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    setup['code'].update({m:digest(HERE/(m+'.py')) for m in MODULES})
    seq = stream(args[0],'report')
    rows = torch.as_tensor(seq[17*4096:81*4096+1].astype('i8'),device='cuda').unfold(0,4097,4096)
    with np.load(f498/'report.npz') as ref:
        eq(ref['target'],rows[:,1:].cpu().numpy())
        eq(ref['text'],rows[:,:-1].cpu().numpy())
        dense = dict(bits=ref['legacy'][0],choice=ref['choice'][0])
    with np.load(f452/'outputs.npz') as source:
        a = {k:source[k] for k in ['chosen','q','cue','tgt']}
        eq(a['chosen'],np.setdiff1d(np.arange(512),previous['chosen']))
        a['q'] += 3072
        a['cue'] += 3072
        filler = np.repeat(source['text'][:,None,:3072],2,axis=1)
        a['prompts'] = np.concatenate([filler,source['ids']],axis=2).astype('i2')
        eq(np.arange(4096)==a['cue'][:,None],a['prompts'][:,0]!=a['prompts'][:,1])
        assert np.all(a['cue']<a['q'])
    a['target'] = rows[:,1:].cpu().numpy()
    return setup,a,rows,model,previous,dense


def measure(a,model,arm,rows=None,count=384):
    if rows is not None:
        results = []
        for i,row in enumerate(rows):
            x = row[None,:-1]
            if arm=='Full':
                z = model(x)
            else:
                z,w,_ = forward(model,x,arm,record=i==0)
                if i==0:
                    a[arm+'_work'] = w
            results.append(earlier.prior.replay.p.price(z[0],row[1:]))
        for field in ('bits','choice'):
            a[arm+'_'+field] = np.stack([r[field] for r in results])
        print(arm,'cost',float(a[arm+'_bits'].mean()),flush=True)
    x = torch.tensor(a['prompts'][:count].reshape(-1,4096).astype('i8'),device='cuda')
    pos = torch.tensor(a['q'][:count].repeat(2),device='cuda')
    ends = torch.tensor(a['tgt'][:count].repeat(2,axis=0),device='cuda')
    scores,top,leaves = [],[],[]
    for i in range(0,len(x),4):
        s = slice(i,i+4)
        if arm=='Full':
            z = model(x[s],(torch.arange(4,device='cuda'),pos[s]))
        else:
            z,_,leaf = forward(model,x[s],arm,pos[s])
            leaves.append(leaf)
        scores.append(z.double().log_softmax(-1).gather(-1,ends[s])/np.log(2))
        top.append(z.argmax(-1))
    if leaves:
        a[arm+'_leaves'] = torch.cat(leaves).reshape(count,2,4,4,-1).cpu().numpy()
    a[arm+'_scores'] = torch.cat(scores).reshape(count,2,2).cpu().numpy()
    a[arm+'_first'] = torch.cat(top).reshape(count,2).cpu().numpy().astype('i2')
    assert np.isfinite(a[arm+'_scores']).all()
    print(arm,'pairs',int(price.wins(a[arm+'_scores']).sum()),flush=True)


def check(model,previous,folder):
    from test_recsa_width import fixtures
    fixtures()
    x = torch.tensor(previous['prompts'][:1,0].astype('i8'),device='cuda')
    y = x.clone()
    y[:,3101:] = (y[:,3101:]+827)%10000
    ref = np.load(folder/'outputs.npz')
    for name in price.NAMES[1:]:
        a,w,_ = forward(model,x,name,record=True,check=True)
        b,_,_ = forward(model,y,name)
        assert torch.equal(a[:,:3101],b[:,:3101]) and not torch.equal(a[:,3101:],b[:,3101:])
        if name!='Recent16':
            measure(previous,model,name,count=8)
            for k in ('leaves','scores','first'):
                eq(previous[name+'_'+k],ref[name+'_'+k][:8])
            eq(w,ref[name+'_work'])
        else:
            eq(w,ref['Search16_work'])


@torch.no_grad()
def main(mode,out,*args):
    torch.set_float32_matmul_precision('highest')
    setup,a,rows,model,previous,dense = sources(args)
    out.mkdir(exist_ok=True,parents=True)
    path = out/'setup.json'
    initial = vector(model)
    measure(a,model,'Full',rows)
    for k,v in dense.items():
        eq(a['Full_'+k],v)
    assert price.wins(a['Full_scores']).sum()>=192
    if mode=='preflight':
        check(model,previous,args[-1])
        setup['observations'] = observations(SPEC,dict(archives=(0,3),matched=(0,384),
                           width=(0,2),temporal=(0,2),causal=(0,3),gates=(0,5)))
        write(path,setup)
        print('All dense words and answer competence, previous widths and controls passed')
        return
    prev = load(path)
    assert all(prev[k]==v for k,v in setup.items()) and not any(o['value'] for o in prev['observations'])
    for arm in price.NAMES[1:]:
        measure(a,model,arm,rows)
    eq(a['Recent16_work'],a['Search16_work'])
    assert torch.equal(vector(model),initial)
    file = out/'outputs.npz'
    if mode=='run':
        with file.open('xb') as f:
            np.savez(f,**a)
    else:
        with np.load(file) as saved:
            assert set(saved.files)==set(a)
            for k,v in a.items():
                eq(v,saved[k],strict=True)
    results = price.summary(a)
    write(out/('scores.json' if mode=='run' else 'verified.json'),
          dict(**results,raw=digest(file),setup=digest(path)))
    print(results['checks'],results['content'],results['width'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    with patch.dict(RULES,Recent16=(16,16)):
        main(sys.argv[1],*map(Path,sys.argv[2:]))
