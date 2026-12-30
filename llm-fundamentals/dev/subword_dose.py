"""F314. Nested substitutions on the F296 training schedule."""
from pathlib import Path
import sys

import numpy as np
import torch

import audit263
import integrity_panel as markers
import prevention_panel as test
import subword_prevention as fit
import subword_recursion as rec
from subword_common import HERE,bind,digest,fingerprint,load,observations,write
from subword_integrity import store

SPEC = HERE.parent/'tasks/00302-subword-dose.json'
MODULES = [*fit.MODULES,'subword_dose','test_subword_dose','audit314']
FITS = {'Four':4,'Eight':8}


def extra(draws):
    """Column zero reproduces the single insertion in F296."""
    rng = np.random.default_rng(3141)
    initial = draws['pos'].ravel()
    pos = np.empty((len(initial),8),dtype=np.int64)
    pos[:,0] = initial
    for k in range(1,8):
        ix = np.arange(len(pos))
        while len(ix):
            pos[ix,k] = rng.integers(64,size=len(ix))
            ix = ix[(pos[ix,:k]==pos[ix,k,None]).any(1)]
    ids = np.column_stack((draws['ids'].ravel(),rng.integers(10000,size=(len(pos),7))))
    assert (np.diff(np.sort(pos,axis=1),axis=1)>0).all()
    return dict(pos=pos,ids=ids)


def prepared(train,starts,placements,width):
    source = np.lib.stride_tricks.sliding_window_view(train,64)[starts.ravel()]
    ix = np.arange(len(source))[:,None]
    pos,ids = (placements[k][:,:width] for k in ('pos','ids'))
    old = source[ix,pos]
    # A private row per training draw, including repeated offsets.
    # The existing F296 step applies column zero to a fresh GPU copy.
    source[ix,pos[:,1:]] = ids[:,1:]
    assert np.array_equal(source[ix[:,0],pos[:,0]],old[:,0])
    return source,old


def exposure(rows,old,placements,n,width):
    m = n*32
    pos,ids = (placements[k][:m,:width] for k in ('pos','ids'))
    old = old[:m]
    count = lambda a:np.bincount(a.reshape(-1),minlength=10000)
    added,removed = count(ids),count(old)
    actual = count(rows[:m])-count(old[:,0])+count(ids[:,0])
    source = actual-added+removed
    assert source.min()>=0 and actual.min()>=0 and actual.sum()==m*64
    return dict(source=source,added=added,removed=removed,actual=actual,
                positions=np.bincount(pos.ravel(),minlength=64),changed=np.count_nonzero(ids!=old))


def relative(lost,previous,correct,first,report):
    item = report['64']
    def kept(key,margin):
        x = item[key]
        return 100*(x['base']-x['correct'])<=margin*x['n']
    return dict(losses=lost<previous,natural=correct>first,tokens=kept('all',1),exact=kept('spans',5))


def controls():
    fit.controls()
    a = dict(n=1000,base=980,correct=970)
    b = dict(n=1000,base=500,correct=450)
    args = [10,11,12,11,{'64':dict(all=a,spans=b)}]
    assert all(relative(*args).values())
    for i,key in [(0,'losses'),(2,'natural')]:
        bad = args.copy()
        bad[i] = 11
        assert not relative(*bad)[key]
    for obj,key in [(a,'tokens'),(b,'exact')]:
        obj['correct'] -= 1
        assert not relative(*args)[key]
        obj['correct'] += 1


def inputs(f257,f259,f263,f292,f296):
    cfg,train,starts,rates,draws,p = fit.inputs(f257,f259,f263,f292)
    assert cfg=={k:v for k,v in load(f296/'setup.json').items() if k in cfg}
    cfg.update(bind(f257,SPEC,MODULES))
    prior = load(f296/'verified.json')
    assert prior==load(f296/'scores.json') and prior['setup']==digest(f296/'setup.json')
    assert prior['updates']['Uniform']['steps']==30000
    assert prior['damage']['Reference']['primary']['lost']==813
    for arm in ('F259','Reference','Uniform'):
        assert digest(f296/(arm+'-markers.npz'))==prior['markers'][arm]
    for suffix,key in [('.pt','weights'),('.npz','raw')]:
        assert digest(f296/('Uniform'+suffix))==prior['updates']['Uniform'][key]
    placements = extra(draws)
    cfg.update(f296=digest(f296/'verified.json'),positions=fingerprint(placements['pos']),
               values=fingerprint(placements['ids']))
    return cfg,train,starts,rates,draws,p,placements,prior


def read(path):
    with np.load(path) as f:
        return dict(f)


def score(out,arm,f257,f259,f263,f296,p,legacy,prior,result,replay):
    model = fit.load_model(out/(arm+'.pt'))
    bank,streams = fit.score(model,p,arm,legacy)
    result['streams'][arm] = streams
    result['markers'][arm] = store(out,arm+'-markers',bank,replay)
    ids = rec.panel(f257,'report')
    raw,error = fit.report(model,ids,out,arm,replay)
    result['updates'][arm]['raw'] = digest(out/(arm+'.npz'))
    ref = read(f263/'Mean.npz')
    base = read(f296/'Uniform.npz')
    old = fit.load_model(f259/'Mean.pt',True)
    a,b = [m.base.table.weight[:10000].cpu().numpy() for m in (old,model)]
    damage = result['damage'][arm] = markers.paired(p,read(f296/'F259-markers.npz'),bank,a,b)
    info = result['arms'][arm] = dict(markers=markers.overview(p,bank),legacy=test.legacy(p,bank),
        report=audit263.measure(raw),tokens=test.report_groups(p,ref,raw),
        uniform=test.report_groups(p,base,raw),change=test.changes(prior['damage']['Reference'],damage),
        change_one=test.changes(prior['damage']['Uniform'],damage))
    n = info['markers']['primary']['natural'][0]['correct']
    lost = damage['primary']['lost']
    previous = prior['damage']['Uniform']['primary']['lost']
    first = prior['arms']['Uniform']['markers']['primary']['natural'][0]['correct']
    gates = test.verdict(result['updates'][arm]['steps'],813,lost,n,info['tokens'])
    gates['relative'] = relative(lost,previous,n,first,info['uniform'])
    gates['prefer'] = gates['decision']=='success' and all(gates['relative'].values())
    result['judgments'][arm] = gates
    print(arm,lost,n,gates)
    return error


def staged(train,starts,placements,width):
    rows,old = prepared(train,starts,placements,width)
    cuda = torch.tensor(rows,device='cuda',dtype=torch.int32)
    return rows,old,cuda


def main(mode,out,f257,f259,f263,f292,f296):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    cfg,train,starts,rates,draws,p,placements,prior = inputs(f257,f259,f263,f292,f296)
    val = rec.panel(f257,'validation')
    original = fit.load_model(f259/'Mean.pt',True)
    legacy = fit.old_packets(original,p)
    cfg['legacy'] = fingerprint(legacy)
    assert cfg['legacy']==load(f296/'setup.json')['legacy']
    seq = np.arange(starts.size).reshape(starts.shape)
    if mode=='preflight':
        out.mkdir(parents=True,exist_ok=True)
        controls()
        rec.oracle()
        fit.reading.controls(p)
        assert rec.check_wire(rec.fresh('Mean',f259),val,f259)>.98
        ref = fit.load_model(f263/'Mean.pt')
        fit.report(ref,rec.panel(f257,'report'),f263,'Mean',True)
        model = fit.load_model(f296/'Uniform.pt')
        bank,streams = fit.score(model,p,'Uniform',legacy)
        assert streams==prior['streams']['Uniform']
        assert store(f296,'Uniform-markers',bank,True)==prior['markers']['Uniform']
        cfg.update(updates={},prepared={})
        for name,width in FITS.items():
            rows,_,gpu = staged(train,starts,placements,width)
            cfg['prepared'][name] = fingerprint(rows)
            for i in range(2):
                expected = train[starts[i,:,None]+np.arange(64)]
                expected[np.arange(32)[:,None],placements['pos'][seq[i],:width]] = placements['ids'][seq[i],:width]
                ix,pos,ids = [torch.as_tensor(x[i],device='cuda') for x in (seq,draws['pos'],draws['ids'])]
                np.testing.assert_array_equal(expected,fit.batch(gpu,ix,'Uniform',pos,ids).cpu().numpy())
            checks = cfg['updates'][name] = fit.check_updates(f259,f263,'Uniform',gpu,seq,draws,val)
            assert checks['initial']==load(f296/'setup.json')['updates']['Uniform']['initial']
            del gpu,rows
        n = dict(prior=5,order=len(seq),placements=seq.size,updates=4,legacy=7808,reference=2048,
                 eligibility=prior['damage']['Uniform']['primary']['ids'],wire=4,criteria=10)
        cfg['observations'] = observations(SPEC,{k:(0,v) for k,v in n.items()})
        return write(out/'setup.json',cfg)

    pre = load(out/'setup.json')
    assert cfg=={k:v for k,v in pre.items() if k not in ('updates','prepared','observations')}
    replay = mode=='verify'
    result = dict(setup=digest(out/'setup.json'),updates={},arms={},streams={},markers={},
                  judgments={},damage={},files={},exposure={})
    for name,width in FITS.items():
        rows,old,gpu = staged(train,starts,placements,width)
        assert fingerprint(rows)==pre['prepared'][name]
        if replay:
            info = load(out/'scores.json')['updates'][name]
            assert digest(out/(name+'-updates.npz'))==info['log']
            assert digest(out/(name+'.pt'))==info['weights']
        else:
            folder = out/name
            folder.mkdir()
            print('F314',name,'replacements',width)
            info = fit.train(folder,'Uniform',f259,gpu,val,seq,rates,draws,pre['updates'][name])
            for suffix in ('.pt','-updates.npz'):
                (folder/('Uniform'+suffix)).rename(out/(name+suffix))
            folder.rmdir()
        result['updates'][name] = info
        assert fingerprint(gpu.cpu().numpy().astype('<u2'))==pre['prepared'][name]
        del gpu
        counts = exposure(rows,old,placements,info['steps'],width)
        result['exposure'][name] = test.summary_exposure(counts,p,True)
        result['files'][name] = store(out,name+'-exposure',counts,replay)
        del rows,old
    errors = {k:score(out,k,f257,f259,f263,f296,p,legacy,prior,result,replay) for k in FITS}
    result['decision'] = result['judgments']['Four']['decision']
    if replay:
        assert result==load(out/'scores.json')
        write(out/'agreement.json',errors)
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==8
    main(sys.argv[1],*map(Path,sys.argv[2:]))
