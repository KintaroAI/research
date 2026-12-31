"""F539. A visible question can itself test each shortlisted source."""
from pathlib import Path
import sys
import numpy as np
import torch

import recsa_visible_loss as loss
import recsa_visible_stats as stats
import recsa_branchread as prior
import recsa_openroute as route
from recsa_mining import save
from recsa_eval import load_reader
from recsa_openstats import strict
from subword_common import HERE,digest,load,write,observations,vector

SPEC = HERE.parent/'tasks/00527-recsa-visible.json'
MODS = ('recsa_visible','recsa_visible_loss','recsa_visible_stats','audit539',
        'recsa_mining','test_recsa_visible')
eq = np.testing.assert_array_equal


def sources(root):
    cfg,files,learner,reader,pilot,panel,old = prior.sources(root)
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    cfg.update(spec_sha256=digest(SPEC))
    files[257] = root/'exp_00257/001_corpus'
    files[258] = root/'exp_00258/001_dense'
    files[533] = root/'exp_00533/001_branchread'
    for n in (257,258,533):
        p = files[n]
        cfg['f'+str(n)] = digest(p/'verified.json')
        r = load(p/'verified.json')
        assert r==load(p/'scores.json')
        assert digest(p/'setup.json')==(r['training']['setup'] if n==258 else r['setup'])
        if n==257:
            assert digest(p/'train.bin')==r['splits']['train']['sha']
        elif n==258:
            assert digest(p/'terminal.pt')==r['training']['weights']
        else:
            assert digest(p/'outputs.npz')==r['raw']
        for k,v in load(p/'setup.json')['code'].items():
            assert digest(HERE/(k+'.py'))==v
            cfg['code'][k] = v
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in MODS})
    for k in ('f257','f258'):
        assert cfg[k]==load(files[441]/'setup.json')[k]
    for k in ('f528','f526','f529','device'):
        assert cfg[k]==load(files[533]/'setup.json')[k]
    model = load_reader(files[258]/'terminal.pt')
    raw = dict(np.load(files[533]/'outputs.npz'))
    prior.verify_inputs(files,panel,old)
    eq(raw['cue'],panel['cue'])
    eq(raw['tgt'],panel['tgt'])
    eq(raw['q'],panel['q'])
    eq(raw['positions'],old['positions'])
    return cfg,files,learner,model,reader,pilot,panel,old,raw


def reference(raw):
    # No panel labels are supplied to the language scorer or to ranking.
    a = dict(q=raw['q'],tgt=raw['tgt'],cue=raw['cue'],positions=raw['positions'],
             finalists=raw['ResidualRaw_idx'],Oracle_scores=raw['Oracle_scores'],Oracle_first=raw['Oracle_first'])
    for k in stats.BASE:
        old = k if k=='ScanKey' else 'Residual'+k
        a[k+'_choice'] = raw[old+'_idx'][:,0]
        for s in ('_slots','_scores','_first'):
            a[k+s] = raw[old+s]
    return a


def qualified(files,learner,model,reader,pilot,panel,old,raw):
    from test_recsa_visible import tests
    tests()
    controls = prior.qualify(reader,files,pilot,panel,old)
    repeated = prior.changed(old,learner)
    ids = raw['ResidualRaw_idx']
    eq(ids,repeated['ResidualRaw_idx'])
    eq(raw['Residual_work'],repeated['Residual_work'])
    eq(prior.corrected(ids,old['Hard_keys'],old['Hard_queries'],old['value']),raw['ResidualKey_idx'])
    anchors = reference(raw)
    for k,first,wins in [('Raw',127,98),('Key',138,104)]:
        matched = old['positions'][raw['Residual'+k+'_idx']]//8==raw['cue'][:,None]//8
        assert matched.any(1).sum()==235 and matched[:,0].sum()==first
        assert strict(anchors[k+'_scores']).sum()==wins
    part = {k:v[:8] for k,v in panel.items()}
    choices = {k:anchors[k+'_slots'][:8] for k in ('Raw','Key')}
    fresh = route.forecasts(reader,part,choices)
    for k,v in fresh.items():
        if k!='unique':
            eq(anchors[k][:8],v)
    x = loss.join(old['key'][ids],old['query'])
    assert x.shape==(384,8,81) and (x[:,0,53:]!=loss.MASK).sum(1).min()>=1
    foreign = np.roll(old['query'],192,axis=0)
    assert np.all((foreign!=old['query']).any(1))
    counts = loss.control(model,files)
    return dict(familiar=counts,pilot_controls=controls,observations=observations(SPEC,
        dict(archives=(0,9),masked=(0,384),visible=(0,512),search=(0,384),pilot=(0,32),
             forecasts=(0,16),causal=(0,4),verdict=(0,4))))


def rerank(model,ids,old):
    # No addresses, targets, evaluation labels or edit-specific values.
    words = old['key'][ids]
    dot = (old['Hard_keys'][ids].astype(float)@old['Hard_queries'][...,None])[...,0]/.07
    value = old['value'][ids]
    assert np.all(np.diff(dot,axis=1)<=1.e-12)
    z = dict(cosine=dot,scalar=value)
    for suffix,shift in [('True',0),('Wrong',192)]:
        prompt = np.roll(old['query'],shift,axis=0)
        r = loss.evidence(model,loss.join(words,prompt),True)
        z[suffix+'_terms'] = r['terms']
        z[suffix+'_states'] = r['states']
        z[suffix+'_score'] = loss.signal(r['terms'])
    for k,m in loss.propose(dot,value,z['True_score'],z['Wrong_score']).items():
        z[k+'_choice'] = ids[np.arange(len(ids)),m]
    return z


@torch.no_grad()
def main(mode,out,root):
    assert mode in ('preflight','run','verify')
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.35)
    cfg,files,learner,model,reader,pilot,panel,old,raw = sources(root)
    nets = (learner,model,reader)
    before = [vector(m) for m in nets]
    out.mkdir(parents=True,exist_ok=True)
    path = out/'setup.json'
    if mode=='preflight':
        cfg.update(qualified(files,learner,model,reader,pilot,panel,old,raw))
        for m,z in zip(nets,before):
            assert torch.equal(vector(m),z)
        write(path,cfg)
        print('F533 anchors and F258 causal evidence passed',flush=True)
        return
    approve = load(path)
    assert all(approve[k]==v for k,v in cfg.items()) and all(o['value']==0 for o in approve['observations'])
    a = reference(raw)
    current = rerank(model,a['finalists'],old)
    for k in set(a)&set(current):
        eq(a[k],current[k])
    a.update(current)
    addresses = {k:route.address(a['q'],a['positions'][a[k+'_choice']]) for k in stats.FORECAST}
    a.update(route.forecasts(reader,panel,addresses))
    for m,z in zip(nets,before):
        assert torch.equal(vector(m),z)
    assert all(np.isfinite(v).all() for v in a.values())
    result = stats.summary(a)
    result.update(raw=save(out/'outputs.npz',a,mode=='verify'),setup=digest(path),
                  storage=int(before[1].numel()),tree=int(raw['Residual_work'].sum()),
                  pieces=int((old['query'][:,4:]!=loss.MASK).sum()))
    print('Evidence and combined outcomes',result['decision'],flush=True)
    if mode=='verify':
        assert result==load(out/'scores.json')
    write(out/('verified.json' if mode=='verify' else 'scores.json'),result)


if __name__=='__main__':
    assert __debug__
    main(sys.argv[1],*map(Path,sys.argv[2:]))
