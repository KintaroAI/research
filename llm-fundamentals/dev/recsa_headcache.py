"""F568. Four ways to choose a compact set of exact keys at identical saved addresses."""
from pathlib import Path
import sys
import numpy as np
import torch
import recsa_contcheck as source
import recsa_contstory as src
import recsa_contpilot as orig
import recsa_grid as grid
import recsa_span as before
import recsa_spanscore as spans
import recsa_headcache_read as read
import recsa_headcache_pilot as pilot
import recsa_headcache_score as score
from test_recsa_headcache import fixtures,decisions
from subword_common import HERE,digest,load,write,observations,vector

SPEC = HERE.parent/'tasks/00556-recsa-headcache.json'
CODE = ('recsa_headcache','recsa_headcache_read','recsa_headcache_pilot',
        'recsa_headcache_score','test_recsa_headcache','audit568')
F559 = 'exp_00559/001_span'


def inputs(root,cache):
    cfg,word,at,_ = before.inputs(root,cache)
    previous = root/F559
    setup = load(previous/'setup.json')
    assert all(setup[k]==v for k,v in cfg.items())
    ref = load(previous/'verified.json')
    assert ref==load(previous/'scores.json') and ref['setup']==digest(previous/'setup.json')
    assert set(ref['decision'].values())=={'success'}
    assert digest(previous/'pilot.npz')==setup['pilot']
    assert all(digest(previous/file)==h for file,h in ref['files'].items())
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in CODE})
    cfg.update(f559=digest(previous/'verified.json'),f559_spec=cfg['spec_sha256'],spec_sha256=digest(SPEC))
    records = {}
    for name in src.GROUPS:
        with np.load(previous/(name+'-outputs.npz')) as f:
            span = records[name] = {k:f[k] for k in ('top','raw','normal','scale')}
        price = score.prior_cost(span,word[name])
        for j,arm in [(0,'Full'),(2,'Stride')]:
            for offset,k in [(0,'raw'),(3,'floor')]:
                gain = word[name]['loss'][:,0]-price[:,j+offset]
                assert abs(gain.mean()-ref[name][arm][k]['saved'][0])<1.e-12
    return cfg,word,at,records


def forecast(reader,x,loc,base,reference):
    log,examples = [],{}
    for i in range(0,len(x),4):
        s = slice(i,i+4)
        history = orig.gpu(x[s,:src.N])
        sample = i in (0,1024)
        z,codes,values = read.forecasts(reader,history,orig.gpu(loc[s]),sample=sample)
        results,guarded = grid.read.forecast(z)
        target = orig.gpu(x[s,-src.COUNT:])
        earlier = {k:f[s] for k,f in base.items()}
        packed = score.pack(z,target,earlier,results,codes)
        actual = -guarded.gather(-1,target[:,None,:,None].expand(-1,4,-1,-1))[...,0].log2()
        np.testing.assert_allclose(actual.cpu().numpy(),score.costs(packed,earlier)[:,4:],rtol=0.,atol=2.e-11)
        short = loc[s]>=read.OLD
        for j in range(4):
            for k in ('top','raw','normal','scale'):
                src.EQ(packed[k][:,j][short],reference[k][s,2][short])
            src.EQ(packed['top'][:,4+j][short],reference['top'][s,5][short])
        log.append(packed)
        if sample:
            examples[f'z{i}'] = z[0].view(torch.uint16).cpu().numpy()
            examples[f'v{i}'] = values.view(torch.uint16).cpu().numpy()
        del results,guarded,z
        if (i+4)%256==0:
            print('reader histories',i+4,flush=True)
    return grid.prev.join(log),examples


@torch.no_grad()
def main(mode,out,root,cache):
    assert __debug__ and mode in ('preflight','run','verify')
    initial,verify = mode=='preflight',mode=='verify'
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.54)
    old = root/grid.F543
    cfg,word,at,earlier = inputs(root,cache)
    lex = dict(np.load(root/src.F534/'lex.npz'))
    panel = dict(np.load(old/'panel.npz'))
    cfg['coverage'] = spans.reach(panel,lex,at)
    cfg['storage'] = score.storage()
    assert cfg['coverage']==load(root/F559/'setup.json')['coverage']
    print('F568 cache',cfg['storage'],flush=True)
    if not initial:
        setup = load(out/'setup.json')
        assert all(setup[k]==v for k,v in cfg.items())
        assert setup['pilot']==digest(out/'pilot.npz')
        assert all(v['value']==0 for v in setup['observations'])
    reader = grid.prev.ev.load_reader(src.path(root,435)/'DenseLong-16384.pt')
    snapshot = vector(reader)
    if initial or verify:
        support = source.check(old,root,panel,lex)
        assert support==load(root/F559/'setup.json')['support']
        sample = dict(np.load(root/before.F552/'pilot.npz'))
        benefits,checks,fields = pilot.qualify(reader,panel,lex,sample)
        assert benefits==load(root/F559/'setup.json')['oracle']
        out.mkdir(exist_ok=True,parents=True)
        proofs = {}
        grid.store(out,'pilot',fields,verify,proofs)
        cfg.update(oracle=benefits,drift=checks,support=support,pilot=proofs['pilot.npz'])
        cfg['observations'] = observations(SPEC,dict(archives=(0,3),openings=(0,786432),
             pilot=(int(min(benefits.values())<.10),64),cache=(0,fixtures()),
             replay=(int(not orig.equivalent(checks)),1920),future=(0,12),projection=(0,10000),
             decisions=(0,decisions())))
        assert torch.equal(vector(reader),snapshot)
        if initial:
            write(out/'setup.json',cfg)
            print('F568 qualification',cfg['observations'],flush=True)
            return
        assert cfg==setup
    files,outcomes = {},{}
    for group in src.GROUPS:
        print('reading',group,flush=True)
        data,examples = forecast(reader,panel[group][src.PILOT:],at[group],word[group],earlier[group])
        grid.store(out,group+'-outputs',dict(data,**examples),verify,files)
        outcomes[group] = data
        gain = word[group]['loss'][:,:1]-score.costs(data,word[group])
        print(group,'savings',gain.mean((0,2)),flush=True)
    assert torch.equal(vector(reader),snapshot)
    report = score.evaluate(panel,lex,at,word,earlier,outcomes)
    report.update(files=files,setup=digest(out/'setup.json'))
    if verify:
        assert report==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),report)
    print('F568',report['criteria'],flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
