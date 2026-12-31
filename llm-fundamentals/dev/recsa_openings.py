"""F528. Fresh balanced panel for the F526 static correction and Age4 reader."""
from pathlib import Path
import sys
import torch
import numpy as np
import audit528
import recsa_eval as ev
import recsa_keyprior as previous
import recsa_openpanel as source
import recsa_openroute as route
import recsa_openstats as scoring
from recsa_mining import save
from recsa_priorrank import feature
from subword_common import HERE,load,digest,write,vector,observations

SPEC = HERE.parent/'tasks/00516-recsa-openings.json'
MODULES = ['recsa_openings','recsa_openpanel','recsa_openroute','recsa_openstats','test_recsa_openings',
           'audit528','recsa_transferage','recsa_deliver','recsa_bands','recsa_eval']
EQ = np.testing.assert_array_equal


def inputs(out,prev,f526,f435):
    cfg,_ = previous.sources(*prev)
    before = load(f526/'setup.json')
    assert all(before[k]==v for k,v in cfg.items())
    for n,path in [('f435',f435),('f526',f526)]:
        final = load(path/'verified.json')
        assert final==load(path/'scores.json') and final['setup']==digest(path/'setup.json')
        cfg[n] = digest(path/'verified.json')
        for m,h in load(path/'setup.json')['code'].items():
            assert digest(HERE/(m+'.py'))==h
            cfg['code'][m] = h
    assert load(f526/'verified.json')['raw']==digest(f526/'outputs.npz')
    assert cfg['f435']=='5f8b7ead2bd47a62d7db5a5980822a02bac7dd9fd2244f2af686d21ee2a6265c'
    assert digest(f435/'DenseLong-16384.pt')==load(f435/'verified.json')['DenseLong']['states'][-1]
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    cfg.update(previous_spec=cfg['spec_sha256'],spec_sha256=digest(SPEC),source=digest(out/'source.json'))
    cfg['code'].update({m:digest(HERE/(m+'.py')) for m in MODULES})
    for k,filename in [('panel','panel.npz'),('rows','rows.json')]:
        assert digest(out/filename)==load(out/'source.json')[k]
    return cfg


def subset(panel,first):
    edge = source.PILOT*2
    ix = slice(0,edge) if first else slice(edge,None)
    return {k:v[ix] for k,v in panel.items()}


@torch.no_grad()
def main(mode,out,f257,cache,f228,f242,f441,f452,f514,f520,f522,f526,f435,root):
    assert __debug__ and mode in ('preflight','run','verify')
    pilot,verify = mode=='preflight',mode=='verify'
    if pilot:
        source.prepare(out,f257,cache,f441,f520,f522,root)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.42)
    previous_paths = (f257,cache,f228,f242,f441,f452,f514,f520,f522)
    cfg = inputs(out,previous_paths,f526,f435)
    old = None
    if not pilot:
        old = load(out/'setup.json')
        assert all(old[k]==v for k,v in cfg.items()) and all(x['value']==0 for x in old['observations'])
        assert digest(out/'pilot.npz')==old['pilot']
    lex = dict(np.load(f441/'pairs.npz'))
    panel = dict(np.load(out/'panel.npz'))
    if pilot:
        audit528.source_check(out,panel,f257,cache,f441,f520,f522,root)
    models = route.models(f441,f520,f526)
    reader = ev.load_reader(f435/'DenseLong-16384.pt')
    frozen = [vector(model) for model in (*models,reader)]
    if pilot or verify:
        views = route.visible(panel,lex)
        idx = route.known_ids(views,panel['cue'])
        EQ(feature(views['key'][idx],lex)>=4,np.arange(len(idx))%2==0)
        route.replay(*models[1:],f257,f441,f452,f514,f520,f526)
        held = subset(panel,True)
        control = route.forecasts(reader,held,route.requests(held,{},True))
        totals = {v:scoring.counts(scoring.strict(control[v+'_scores'])) for v in ('Oracle','Wrong')}
        print('pilot',totals,flush=True)
        assert scoring.qualifies(totals['Oracle'],totals['Wrong'])
        cfg['pilot'] = save(out/'pilot.npz',control,verify)
        cfg['controls'] = totals
        cfg['observations'] = observations(SPEC,dict(archives=(0,6),pairs=(0,len(idx)//2),
                 visibility=(0,len(idx)),reader=(0,len(held['q'])),locator=(0,384),
                 accounting=(0,scoring.fixtures())))
        if pilot:
            for model,before in zip((*models,reader),frozen):
                assert torch.equal(vector(model),before)
            write(out/'setup.json',cfg)
            print('F528 setup passed',flush=True)
            return
        assert cfg==old
    report = subset(panel,False)
    inputs_now = route.visible(report,lex)
    ranks = route.rank(models,inputs_now)
    choices = {k:inputs_now['positions'][ranks[k][:,0]] for k in route.METHODS}
    for label,pos in choices.items():
        print(label,scoring.counts(pos//8==report['cue']//8),flush=True)
    forecast = route.forecasts(reader,report,route.requests(report,choices,False))
    # The shared bank is a label-assisted diagnostic. It cannot enter live scoring.
    common = route.common_bank(inputs_now,ranks,report['cue'])
    result = scoring.report(report,inputs_now,ranks,common,forecast)
    for model,before in zip((*models,reader),frozen):
        assert torch.equal(vector(model),before)
    raw = dict(inputs_now,**ranks,**common,**forecast)
    result.update(setup=digest(out/'setup.json'),raw=save(out/'outputs.npz',raw,verify))
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print('F528',result['decision'],result['change'],flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
