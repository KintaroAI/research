"""F321. Second paired tree training, new offsets in the open report."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

import audit263
import subword_dose as dose
import subword_prevention as fit
import subword_recursion as rec
from subword_common import HERE,bind,cosine,digest,fingerprint,load,observations,stream,vector,write
from subword_tree import Tree

SPEC = HERE.parent/'tasks/00309-subword-repeat.json'
MODULES = [*dose.MODULES,'subword_repeat','test_subword_repeat','audit321']
TRAINED = ('Plain','Random')
N = 30000


def sample(size):
    rng = np.random.default_rng(3213)
    choices = np.broadcast_to(np.arange(64,dtype=np.uint8),(size,64)).copy()
    index = np.arange(size)
    for j in range(8):
        col = rng.integers(j,64,size)
        choices[:,j],choices[index,col] = choices[index,col],choices[:,j].copy()
    positions = choices[:,:8].astype('i8')
    assert np.all(np.diff(np.sort(positions,axis=1),axis=1)>0)
    return positions,rng.integers(0,10000,size=(size,8))


def prepare(source,starts,positions,replacements):
    rows = np.lib.stride_tricks.sliding_window_view(source,64)[starts.ravel()]
    other = rows.copy()
    which = np.arange(len(rows))[:,None]
    other[which,positions] = replacements
    np.testing.assert_array_equal(other[which,positions],replacements)
    return {'Plain':rows,'Random':other}


def split(source):
    return source[768*np.arange(2048)[:,None]+384+np.arange(64)]


def fresh(f259):
    torch.manual_seed(3211)
    model = Tree('Mean')
    source = torch.load(f259/'Mean.pt',weights_only=True,map_location='cpu')
    missing,extra = model.load_state_dict(source,strict=False)
    assert not extra and set(missing)=={'levels','queries'}
    state = model.state_dict()
    assert all(torch.equal(state[k],v) for k,v in source.items())
    return model.cuda()


def inputs(f257,f259,f263,f314):
    cfg = bind(f257,SPEC,MODULES)
    assert '4090' in cfg['device']
    for tag,path,name in [('f259',f259,'Mean'),('f263',f263,'Mean'),('f314',f314,'Eight')]:
        meta,r = load(path/'setup.json'),load(path/'verified.json')
        assert r==load(path/'scores.json') and r['setup']==digest(path/'setup.json')
        for k in ('f257','f259','f263'):
            if k in cfg:
                assert meta[k]==cfg[k]
        for k,h in meta['code'].items():
            assert digest(HERE/(k+'.py'))==h
        cfg[tag] = digest(path/'verified.json')
        assert digest(path/(name+'.pt'))==r['updates'][name]['weights']
        assert digest(path/(name+'.npz'))==r['updates'][name]['raw']
    source = stream(f257,'train')
    ids = split(stream(f257,'report'))
    assert ids.dtype==np.uint16 and len(set(map(bytes,ids)))==2048
    original = rec.panel(f257,'report').astype('<u2')
    assert set(map(bytes,ids)).isdisjoint(map(bytes,original))
    starts = np.random.default_rng(3212).integers(len(source)-63,size=(N,32))
    rates = cosine(N,1000,.00025)
    with np.load(f263/'Mean-updates.npz') as archive:
        np.testing.assert_array_equal(archive['rates'],rates)
        assert not np.array_equal(archive['starts'],starts)
    positions,replacements = sample(starts.size)
    rows = prepare(source,starts,positions,replacements)
    cfg.update(starts=fingerprint(starts),rates=fingerprint(rates),test=fingerprint(ids),
               positions=fingerprint(positions),replacements=fingerprint(replacements),
               prepared={k:fingerprint(a) for k,a in rows.items()})
    cfg['initial'] = fingerprint(vector(fresh(f259)).cpu().numpy())
    return cfg,ids.astype('i8'),starts,rates,rows


def comparison(plain,random):
    first,second = plain.all(1),random.all(1)
    sample = np.random.default_rng(3214).integers(len(first),size=(5000,len(first)),dtype='i4')

    def gap(x):
        return dict(estimate=float(x.mean()),ci95=np.quantile(x[sample].mean(1),[.025,.975]).tolist())

    return dict(exact=gap(second.astype(float)-first),tokens=gap(random.mean(1)-plain.mean(1)),
                fixed=int((second&~first).sum()),damaged=int((first&~second).sum()))


def decision(done,levels,gaps):
    if not done:
        return 'inconclusive'
    good = (gaps['exact']['estimate']>=.20 and levels[-1]['clean']['exact']>=.75
            and min(gaps[k]['ci95'][0] for k in ('tokens','exact'))>0
            and all(k['clean']['acc']>=.30+k['shuffle']['acc'] for k in levels))
    return 'success' if good else 'negative'


def controls():
    good = dict(exact=dict(estimate=.20,ci95=[.001,.33]),tokens=dict(ci95=[.001,.1]))
    levels = [dict(clean=dict(exact=.75,acc=.81),shuffle=dict(acc=.50))]
    assert decision(True,levels,good)=='success'
    assert decision(False,levels,good)=='inconclusive'
    levels[0]['shuffle']['acc'] = .52
    assert decision(True,levels,good)=='negative'
    levels[0]['shuffle']['acc'] = .50
    for k in ('exact','tokens'):
        good[k]['ci95'][0] = 0.
        assert decision(True,levels,good)=='negative'
        good[k]['ci95'][0] = .001


def preflight(out,cfg,rows,val,f257,f259,f263,f314):
    controls()
    rec.oracle()
    assert rec.check_wire(fresh(f259),val,f259)>.98
    old = rec.fresh('Mean',f259)
    new = fresh(f259)
    assert not torch.equal(old.queries,new.queries) and not torch.equal(old.levels,new.levels)
    ids = rec.panel(f257,'report')
    for folder,name in [(f263,'Mean'),(f314,'Eight')]:
        fit.report(fit.load_model(folder/(name+'.pt')),ids,folder,name,True)
    cfg['replayed'] = True
    cfg['loss'] = {}
    for name,values in rows.items():
        x,y = torch.as_tensor(values[:64],device='cuda',dtype=torch.long).chunk(2)
        model = fresh(f259)
        initial = vector(model)
        assert fingerprint(initial.cpu().numpy())==cfg['initial']
        step = fit.fresh_step(model,x)
        first = step(x,torch.tensor(0.,device='cuda'))
        assert torch.isfinite(first).all() and first[1]>0 and torch.equal(vector(model),initial)
        cfg['loss'][name] = first[0].item()
        next_values = step(y,torch.tensor(.00001,device='cuda'))
        assert torch.isfinite(next_values).all() and not torch.equal(vector(model),initial)
    assert len(set(cfg['loss'].values()))==2
    n = dict(prior=4,draws=len(rows['Plain']),panel=len(ids),archive=4096,
             initial=2,updates=4,wire=4,decision=5)
    cfg['observations'] = observations(SPEC,{k:(0,v) for k,v in n.items()})
    write(out/'setup.json',cfg)


def train(out,name,f259,rows,starts,rates,val,meta):
    model = fresh(f259)
    assert fingerprint(vector(model).cpu().numpy())==meta['initial']
    data = torch.tensor(rows,dtype=torch.long,device='cuda').view(N,32,64)
    lr = torch.as_tensor(rates,device='cuda')
    step = fit.fresh_step(model,data[0])
    log = torch.empty((N,7),device='cuda')
    history = {}
    torch.cuda.synchronize()
    start = time.monotonic()
    for i in range(N+1):
        if i:
            log[i-1].copy_(step(data[i-1],lr[i-1]))
        if i==1:
            np.testing.assert_allclose(log[0,0].item(),meta['loss'][name],rtol=1e-6,atol=1e-6)
        if i and i%100==0:
            assert torch.isfinite(log[i-100:i]).all()
            if i%1000==0:
                print(name,i,float(log[i-100:i,0].mean()),time.monotonic()-start)
        if i in fit.test.CHECKPOINTS:
            score = history[str(i)] = rec.evaluate(model,val)
            print(name,i,'validation',[round(x['acc'],5) for x in score])
            if i==10000 and rec.should_stop(history):
                break
    elapsed = time.monotonic()-start
    assert fingerprint(data.cpu().numpy().astype('<u2'))==meta['prepared'][name]
    trace = out/(name+'-updates.npz')
    with trace.open('xb') as f:
        np.savez(f,starts=starts[:i],rates=rates[:i],log=log[:i].cpu().numpy())
    ckpt = out/(name+'.pt')
    with ckpt.open('xb') as f:
        torch.save(model.state_dict(),f)
    return dict(steps=i,seconds=elapsed,history=history,log=digest(trace),weights=digest(ckpt))


def main(mode,out,f257,f259,f263,f314):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    cfg,ids,starts,rates,rows = inputs(f257,f259,f263,f314)
    val = rec.panel(f257,'validation')
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        return preflight(out,cfg,rows,val,f257,f259,f263,f314)
    meta = load(out/'setup.json')
    assert meta['replayed'] and cfg=={k:v for k,v in meta.items() if k not in ('observations','loss','replayed')}
    replay = mode=='verify'
    result = dict(setup=digest(out/'setup.json'),arms={},updates={},raw={})
    for name in TRAINED:
        if replay:
            info = load(out/'scores.json')['updates'][name]
            assert digest(out/(name+'-updates.npz'))==info['log']
            assert digest(out/(name+'.pt'))==info['weights']
        else:
            info = train(out,name,f259,rows[name],starts,rates,val,meta)
        result['updates'][name] = info
    assert result['updates']['Plain']['history']['0']==result['updates']['Random']['history']['0']
    hits,errors = {},{}
    for name,path in [('Plain',out),('Random',out),('Mean',f263),('Eight',f314)]:
        model = fit.load_model(path/(name+'.pt'))
        raw,errors[name] = fit.report(model,ids,out,name,replay)
        result['raw'][name] = digest(out/(name+'.npz'))
        result['arms'][name] = audit263.measure(raw)
        hits[name] = raw['pred'][3,0]==ids
        print(name,hits[name].mean(),hits[name].all(1).sum())
    result['paired'] = dict(fresh=comparison(hits['Plain'],hits['Random']),
                            archived=comparison(hits['Mean'],hits['Eight']))
    done = all(record['steps']==N for record in result['updates'].values())
    result['decision'] = decision(done,result['arms']['Random']['levels'],result['paired']['fresh'])
    print(result['decision'],result['paired'])
    if replay:
        assert result==load(out/'scores.json')
        write(out/'agreement.json',errors)
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==7
    main(sys.argv[1],*map(Path,sys.argv[2:]))
