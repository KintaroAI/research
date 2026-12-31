"""F559. Fixed retrieved addresses. Reopen wider chronological spans at three resolutions."""
from pathlib import Path
import sys
import numpy as np
import torch

import recsa_contcheck as source
import recsa_contstory as src
import recsa_contpilot as old
import recsa_grid as prior
import recsa_gridread as compact
import recsa_spanread as read
import recsa_spanpilot as pilot
import recsa_spanscore as score
from test_recsa_span import fixtures,decisions
from subword_common import HERE,digest,load,write,observations,vector

SPEC = HERE.parent/'tasks/00547-recsa-span.json'
CODE = ('recsa_span','recsa_spanread','recsa_spanpilot','recsa_spanscore','test_recsa_span','audit559')
F552 = 'exp_00552/001_grid'


def inputs(root,cache):
    before = root/prior.F543
    folder = root/F552
    cfg,word = prior.inputs(before,root,cache)
    archived = load(folder/'setup.json')
    assert all(archived[k]==v for k,v in cfg.items())
    ref = load(folder/'verified.json')
    assert ref==load(folder/'scores.json') and ref['setup']==digest(folder/'setup.json')
    assert set(ref['decision'].values())=={'success'}
    assert digest(folder/'pilot.npz')==archived['pilot']
    assert all(digest(folder/file)==h for file,h in ref['files'].items())
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in CODE})
    cfg.update(f552=digest(folder/'verified.json'),f552_spec=cfg['spec_sha256'],spec_sha256=digest(SPEC))
    prior_score,at = {},{}
    for group in src.GROUPS:
        with np.load(folder/(group+'-outputs.npz')) as f:
            earlier = prior_score[group] = {k:f[k] for k in ('normal','raw','top','scale')}
        v = compact.costs(earlier,word[group])
        for i,k in [(2,'raw'),(5,'floor')]:
            gain = word[group]['loss'][:,0]-v[:,i]
            assert abs(gain.mean()-ref[group]['Fixed'][k]['saved'][0])<1.e-12
        if group!='Intact':
            with np.load(folder/(group+'-Fixed.npz')) as bank:
                at[group] = bank['at'].astype('i8')
                src.EQ(bank['work'],126)
    at['Intact'] = at['Removed']
    return cfg,word,at,prior_score


def forecast(model,x,at,base,earlier):
    log = []
    examples = {}
    for i in range(0,len(x),4):
        s = slice(i,i+4)
        history = old.gpu(x[s,:src.N])
        centers = old.gpu(at[s])
        z = read.forecasts(model,history,centers)
        values,guarded = compact.forecast(z)
        target = old.gpu(x[s,-src.COUNT:])
        baseline = {name:v[s] for name,v in base.items()}
        packed = compact.pack(z,target,values,baseline)
        actual = -guarded.gather(-1,target[:,None,:,None].expand(-1,3,-1,-1))[...,0].log2()
        np.testing.assert_allclose(actual.cpu().numpy(),compact.costs(packed,baseline)[:,3:],rtol=0.,atol=2.e-11)
        short = at[s]>=15360
        # Every fallback should retain the original 8-slot response exactly.
        for j in range(3):
            for k in ('top','raw','normal','scale'):
                src.EQ(packed[k][:,j][short],earlier[k][s,2][short])
            src.EQ(packed['top'][:,3+j][short],earlier['top'][s,5][short])
        log.append(packed)
        if i in (0,1024):
            examples[f'z{i}'] = z[0].view(torch.uint16).cpu().numpy()
        del values,guarded,z
        if (i+4)%256==0:
            print('reader histories',i+4,flush=True)
    return prior.prev.join(log),examples


@torch.no_grad()
def main(mode,out,root,cache):
    assert __debug__ and mode in ('preflight','run','verify')
    initial,verify = mode=='preflight',mode=='verify'
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.54)
    before = root/prior.F543
    cfg,word,at,earlier = inputs(root,cache)
    lex = dict(np.load(root/src.F534/'lex.npz'))
    panel = dict(np.load(before/'panel.npz'))
    cfg['coverage'] = score.reach(panel,lex,at)
    print('F559 coverage',cfg['coverage'],flush=True)
    if not initial:
        setup = load(out/'setup.json')
        assert all(setup[k]==v for k,v in cfg.items())
        assert setup['pilot']==digest(out/'pilot.npz')
        assert all(v['value']==0 for v in setup['observations'])
    reader = prior.prev.ev.load_reader(src.path(root,435)/'DenseLong-16384.pt')
    snapshot = vector(reader)
    if initial or verify:
        support = source.check(before,root,panel,lex)
        assert support==load(root/F552/'setup.json')['support']
        sample = dict(np.load(root/F552/'pilot.npz'))
        benefits,checks,fields = pilot.qualify(reader,panel,lex,sample)
        assert benefits==load(root/F552/'setup.json')['oracle']
        out.mkdir(exist_ok=True,parents=True)
        proofs = {}
        prior.store(out,'pilot',fields,verify,proofs)
        cfg.update(oracle=benefits,drift=checks,support=support,pilot=proofs['pilot.npz'])
        cfg['observations'] = observations(SPEC,dict(archives=(0,2),geometry=(0,786432),
             pilot=(int(min(benefits.values())<.10),64),layout=(0,fixtures()),
             replay=(int(not old.equivalent(checks)),1536),future=(0,12),projection=(0,10000),
             decisions=(0,decisions())))
        assert torch.equal(vector(reader),snapshot)
        if initial:
            write(out/'setup.json',cfg)
            print('F559 qualification',cfg['observations'],flush=True)
            return
        assert cfg==setup
    files,outcomes = {},{}
    for group in src.GROUPS:
        print('reading',group,flush=True)
        data,examples = forecast(reader,panel[group][src.PILOT:],at[group],word[group],earlier[group])
        prior.store(out,group+'-outputs',dict(data,**examples),verify,files)
        outcomes[group] = data
        gain = word[group]['loss'][:,:1]-compact.costs(data,word[group])
        print(group,'savings',gain.mean((0,2)),flush=True)
    assert torch.equal(vector(reader),snapshot)
    report = score.evaluate(panel,word,earlier,outcomes)
    report.update(files=files,setup=digest(out/'setup.json'))
    if verify:
        assert report==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),report)
    print('F559',report['criteria'],flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
