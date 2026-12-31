"""F523. Frozen F516 reader with F520 learned addresses, no additional training."""
from pathlib import Path
import sys
import numpy as np
import torch

import recsa_transferage as prior
import recsa_index as index
import recsa_hitcheck as retrieval
from recsa_minedread_metrics import summary, LOCATORS, CASES, SEARCH, wins
from subword_common import HERE,digest,load,write,vector,observations

SPEC = HERE.parent/'tasks/00511-recsa-minedread.json'
MODULES = ['recsa_minedread','recsa_minedread_metrics','test_recsa_minedread','audit523']
eq = np.testing.assert_array_equal


def sources(paths):
    cfg,reader,data,a = prior.inputs(paths[:-3])
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    cfg['spec_sha256'] = digest(SPEC)
    for n,f in zip((514,516,520),paths[-3:],strict=True):
        old = load(f/'setup.json')
        result = load(f/'verified.json')
        assert result==load(f/'scores.json') and result['setup']==digest(f/'setup.json')
        assert result['raw']==digest(f/'outputs.npz') and old['f452']==cfg['f452']
        for k,v in old['code'].items():
            assert digest(HERE/(k+'.py'))==v
            cfg['code'][k] = v
        cfg['f'+str(n)] = digest(f/'verified.json')
        cfg['device'+str(n)] = old['device']
    cfg['code'].update({m:digest(HERE/(m+'.py')) for m in MODULES})
    assert cfg['f514']==old['f514'] and cfg['f441']==old['f441']
    for name in LOCATORS[1:]:
        assert result['training'][name]['weights'][-1]==digest(paths[-1]/(name+'-2048.pt'))
    assert digest(paths[7]/'lookup-8192.pt')==load(paths[7]/'verified.json')['training']['weights'][-1]
    with np.load(paths[-2]/'outputs.npz') as ref:
        for key in a:
            eq(a[key],ref[key])
        for c in CASES:
            for method in ('Age4',*SEARCH):
                for suffix in ('first','scores'):
                    key = c+method+'_'+suffix
                    a[c+('' if method=='Age4' else 'Base')+method+'_'+suffix] = ref[key]
    with np.load(paths[-3]/'outputs.npz') as true:
        eq(true['chosen'],a['chosen'])
        eq(true['tgt'],a['tgt'])
        eq(true['q'],a['Gap_q'])
        eq(true['cue'],a['Gap_cue'])
        a.update(oracle_scores=true['True128_scores'],oracle_first=true['True128_first'])
        a['oracle'] = wins(a['oracle_scores']).astype(bool)
    assert a['oracle'].sum()==297
    return cfg,reader,data,a


def route(cfg,paths,c,a,preflight):
    """Encode both panels. Gap uses saved F520 proposals after checking their reproduction."""
    with np.load(paths[7]/'pairs.npz') as raw:
        lex = {k:raw[k] for k in ('labels','complete')}
    q = a[c+'_q']
    pos,k,h,b = prior.prior.mentions.panel(a[c+'_ids'],q,lex,True)
    assert len(b)==385 and np.diff(b).min()>=8
    a[c+'_positions'],a[c+'_borders'] = pos,b
    labels = ('remote','keys','queries','Scan','Group','work')
    with np.load(paths[-1]/'outputs.npz') as gap,np.load(paths[10]/'outputs.npz') as orig:
        for key in ('positions','borders'):
            eq(a[c+'_'+key],orig[c+'16384_'+key])
            if c=='Gap':
                eq(a[c+'_'+key],gap[key])
        if c=='Gap':
            eq(a['oracle'],gap['oracle'])
            eq(a[c+'_cue'],gap['cue'])
        for lab in LOCATORS:
            if preflight and lab!='Base' and c=='Lead':
                continue
            model = index.embed(paths[7])
            if lab!='Base':
                state = torch.load(paths[-1]/(lab+'-2048.pt'),map_location='cpu',weights_only=True)
                eq(model.words.cpu().numpy(),state['words'].numpy())
                model.load_state_dict(state)
            before = vector(model)
            live = retrieval.rank(model,k,h,b)
            assert torch.equal(before,vector(model))
            p = c+lab
            if c=='Gap':
                row = {s:gap[lab+'_'+s] for s in labels}
            else:
                row = live
            if c=='Gap' or lab=='Base':
                ref = row if c=='Gap' else {s:orig['Lead16384_'+s] for s in ('remote','work')}
                delta = float(np.max(abs(live['remote']-ref['remote'])))
                print(p,'max absolute locator score change',delta,flush=True)
                assert delta<=1.e-5
                cfg[p+'_error'] = delta
                eq(live['work'],ref['work'])
                for method in SEARCH:
                    ix = row[method][:,0] if c=='Gap' else orig['Lead16384_'+('exact' if method=='Scan' else 'tree')]
                    eq(live[method][:,0],ix)
            if c=='Lead':
                for key in ('keys','queries','remote'):
                    a[p+'_'+key] = row[key]
            for method in SEARCH:
                ids = row[method]
                assert np.all((ids>=b[:-1,None])&(ids<b[1:,None]))
                s = p+method
                a[s+'_top'] = ids
                a[s+'_address'] = prior.intervention(q,pos[ids[:,0]],method)
                a[s+'_work'] = np.diff(b) if method=='Scan' else row['work']
                if lab=='Base':
                    for field in ('address','work'):
                        eq(a[s+'_'+field],a[c+method+'_'+field])


def reference(reader,a):
    from test_recsa_minedread import fixtures
    import test_recsa_transferage
    fixtures()
    test_recsa_transferage.qualify(reader,a)
    for case in CASES:
        x = torch.tensor(a[case+'_ids'][:2].reshape(4,-1).astype('i8'),device='cuda')
        q = torch.tensor(a[case+'_q'][:2].repeat(2),device='cuda')
        t = torch.tensor(a['tgt'][:2].repeat(2,axis=0),device='cuda',dtype=torch.long)
        for search in SEARCH:
            s = case+'Base'+search
            slots = torch.tensor(a[s+'_address'][:2].repeat(2,axis=0),device='cuda')
            z,_ = prior.prior.deliver.forward(reader,x,q,slots)
            score = z.double().log_softmax(-1).gather(-1,t)/np.log(2)
            eq(score.cpu().numpy(),a[s+'_scores'][:2].reshape(4,2))
            eq(z.argmax(-1).cpu().numpy(),a[s+'_first'][:2].reshape(4))
    for p,n in [('GapAge4',0),('LeadAge4',295),('GapBaseScan',103),('GapBaseGroup',88)]:
        assert wins(a[p+'_scores']).sum()==n


@torch.no_grad()
def main(mode,out,*paths):
    assert __debug__ and mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.36)
    cfg,reader,data,a = sources(paths)
    before = vector(reader)
    out.mkdir(parents=True,exist_ok=True)
    # Preserve each archived model's original device. BF16 locator scores drifted on the reader GPU.
    locator_device = 1 if torch.cuda.device_count()>1 else 0
    if locator_device:
        torch.cuda.set_per_process_memory_fraction(.12,device=locator_device)
    with torch.cuda.device(locator_device):
        cfg['locator_device'] = torch.cuda.get_device_name()
        for c in CASES:
            route(cfg,paths,c,a,mode=='preflight')
        torch.cuda.empty_cache()
    path = out/'setup.json'
    if mode=='preflight':
        reference(reader,a)
        assert torch.equal(before,vector(reader))
        cfg['observations'] = observations(SPEC,dict(archives=(0,6),visibility=(0,768),
                   search=(0,768),reader=(0,16),fallback=(0,2),arithmetic=(0,4),gates=(0,4)))
        write(path,cfg)
        print('Placement, archived rankings, identity tests and actual reader controls passed')
        return
    setup = load(path)
    assert all(setup[k]==v for k,v in cfg.items()) and all(d['value']==0 for d in setup['observations'])
    for case in CASES:
        for lab in LOCATORS[1:]:
            for method in SEARCH:
                prior.compute(reader,data,a,case,lab+method)
                assert torch.equal(before,vector(reader))
    record = summary(a)
    print(record['decision'])
    raw = out/'outputs.npz'
    if mode=='verify':
        with np.load(raw) as old:
            assert set(old.files)==set(a)
            for k,v in a.items():
                eq(old[k],v,strict=True)
    else:
        with raw.open('xb') as f:
            np.savez(f,**a)
    record.update(raw=digest(raw),setup=digest(path))
    if mode=='verify':
        assert record==load(out/'scores.json')
    write(out/('verified.json' if mode=='verify' else 'scores.json'),record)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
