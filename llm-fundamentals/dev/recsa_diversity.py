"""F519. One causal locator decision, component diagnostics and all corresponding reader outputs."""
from pathlib import Path
import sys
import numpy as np
import torch

import recsa_closer as previous
from recsa_relocate import measure
import recsa_deliver as read
import recsa_diversity_search as search
import recsa_diversity_metrics as stats
from subword_common import HERE,load,write,digest,vector,observations

SPEC = HERE.parent/'tasks/00507-recsa-diversity.json'
CODE = ('recsa_diversity','recsa_diversity_search','recsa_diversity_metrics',
        'test_recsa_diversity','audit519','audit519_search')
eq = np.testing.assert_array_equal


def sources(args):
    cfg,model,a,reference = previous.sources(args[:-1])
    previous.shift(a)
    f515 = args[-1]
    report = load(f515/'verified.json')
    assert report==load(f515/'scores.json') and report['raw']==digest(f515/'outputs.npz')
    assert report['setup']==digest(f515/'setup.json')
    setup = load(f515/'setup.json')
    assert all(setup[k]==v for k,v in cfg.items())
    with np.load(f515/'outputs.npz') as ref:
        for k,v in a.items():
            eq(v,ref[k],strict=True)
        for c in stats.CASES:
            for arm in ('Group','Shuffle','Scan'):
                for field in ('scores','first','weights'):
                    label = c+arm+'_'+field
                    a[label] = ref[label]
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    cfg.update(parent515=cfg['spec_sha256'],spec_sha256=digest(SPEC),f515=digest(f515/'verified.json'))
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in CODE})
    return cfg,model,a,reference


def lookup(a,f441,f444,qualify):
    original,saved = [dict(np.load(p/'outputs.npz')) for p in (f441,f444)]
    info = {}
    for c in stats.CASES:
        k = c+'16384_'
        keys,q = saved[k+'keys'],saved[k+'queries']
        positions,borders = original[k+'positions'],original[k+'borders']
        eq(original[k+'q'],a[c+'_q'])
        assert np.all(np.isfinite(keys)) and np.all(np.isfinite(q))
        if qualify:
            info[c+'_scan_error'] = search.anchor(keys,q,positions,borders,saved,original,c)
        selection = search.route(keys,q,positions,borders)
        info[c+'_digest'] = search.route_digest(selection)
        a.update({c+key:value for key,value in selection.items()})
        a[c+'_positions'],a[c+'_borders'] = positions,borders
        for arm in (*stats.COMPONENTS,*stats.POLICY):
            tag = c+arm
            address = read.address(a[c+'_q'],a[tag+'_proposal'])
            address[:,1] = a[c+'_q']-128
            a[tag+'_address'] = address
            if arm in search.POLICIES:
                parts = [a[c+m+'_cost'] for m in search.POLICIES[arm]]
                a[tag+'_cost'] = np.stack(parts).sum(0)
                assert np.all(a[tag+'_cost']==search.BUDGET)
            else:
                a[tag+'_cost'] = np.full(128,a[tag+'_nodes'].shape[1],dtype='i4')
    return info


def controls(model,a,reference):
    from test_recsa_diversity import fixtures
    from test_recsa_closer import qualify
    fixtures()
    # F515 qualify expects the unchanged source and parent plus an age-128 correction.
    qualify(model,a,reference)
    for c in stats.CASES:
        for arm in ('Group','Shuffle'):
            fields = [c+arm+'_'+m for m in ('scores','first','weights')]
            old = {k:a[k] for k in fields}
            measure(model,a,c,arm)
            for k in fields:
                eq(old[k],a[k],strict=True)
    first,second,scan = [stats.wins(a['Gap'+k+'_scores']) for k in ('Group','Shuffle','Scan')]
    assert first.sum()==second.sum()==19 and (first*second).sum()==10 and scan.sum()==27
    assert stats.wins(a['LeadAge4_scores']).sum()==83 and stats.wins(a['GapAge4_scores']).sum()==0


def check_read(a,case,policy):
    prefix = case+policy
    for k in ('proposal','address','first','scores','weights'):
        values = np.stack([a[case+m+'_'+k] for m in search.POLICIES[policy]])
        expected = values[a[prefix+'_selection'],np.arange(128)]
        eq(a[prefix+'_'+k],expected,strict=True)


def postcheck(a,f511):
    # Access label-based predictions only after running the selected reader.
    with np.load(f511/'outputs.npz') as reference:
        for key in ('cue','q'):
            eq(a['Gap_'+key],reference['original_'+key])
        eq(a['tgt'],reference['original_tgt'])
        eq(a['chosen'],reference['original_chosen'])
        a['oracle'] = stats.wins(reference['original_True128_scores']).astype(bool)
        assert a['oracle'].sum()==90
        for arm in (*stats.COMPONENTS,*stats.POLICY):
            tag = 'Gap'+arm
            hit = a[tag+'_address'][:,0]==reference['original_True_source']
            for field in ('scores','first'):
                eq(a[tag+'_'+field][hit],reference['original_True128_'+field][hit])


@torch.no_grad()
def main(mode,out,*args):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.36)
    setup,model,a,reference = sources(args)
    initial = vector(model)
    out.mkdir(exist_ok=True,parents=True)
    path = out/'setup.json'
    setup.update(lookup(a,args[7],args[8],mode=='preflight'))
    if mode=='preflight':
        controls(model,a,reference)
        assert torch.equal(initial,vector(model))
        setup['observations'] = observations(SPEC,dict(archives=(0,10),visibility=(0,256),search=(0,256),
                                 reader=(0,512),work=(0,768),selection=(0,4),gates=(0,4)))
        write(path,setup)
        print('Verified F444 rankings, complete scans, exact budgets, F515 controls and causal reads.')
        return
    prev = load(path)
    assert all(prev[k]==v for k,v in setup.items()) and not any(t['value'] for t in prev['observations'])
    for c in stats.CASES:
        # Compute decisions from locator scores before any component-only diagnostic read.
        for arm in (*stats.POLICY,*stats.COMPONENTS):
            measure(model,a,c,arm)
            assert torch.equal(initial,vector(model))
        for p in stats.POLICY:
            check_read(a,c,p)
    postcheck(a,args[10])
    result = stats.summary(a)
    dest = out/'outputs.npz'
    if mode=='verify':
        with np.load(dest) as saved:
            assert set(a)==set(saved.files)
            for k,v in a.items():
                eq(v,saved[k],strict=True)
    else:
        with dest.open('xb') as f:
            np.savez(f,**a)
    write(out/('verified.json' if mode=='verify' else 'scores.json'),
          dict(**result,setup=digest(path),raw=digest(dest)))
    print(result['decision'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
