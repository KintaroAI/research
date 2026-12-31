"""F502. Frozen retrieval policies on exactly matched name edits."""
from pathlib import Path
import sys

import numpy as np
import torch

import namecheck_panel as panel
import namecheck_reader as reader
import namecheck_scores as scores
from subword_common import HERE,digest,load,observations,write,vector

SPEC = HERE.parent/'tasks/00490-subword-namecheck.json'
MODULES = ('namecheck_reader','namecheck_panel','namecheck_scores','subword_namecheck',
           'test_subword_namecheck','audit502','fidelity_scores','recsa_eval','recsa_interrupt',
           'subword_pairs','story_corpus')
eq = np.testing.assert_array_equal


def qualify(model,anchor,raw,f496,cfg):
    from test_subword_namecheck import tests
    tests()
    cfg['device_check'] = panel.cross_device(model,anchor,f496)
    cfg['batch_error'] = reader.fixtures(model,raw)
    z = reader.query(model,raw['LeadText'],raw['LeadQ'],'Full')
    sample = scores.measure(z,raw['tgt'],scores.logprobs(z))
    cfg['wins'] = int(sample['strict'].sum())
    assert cfg['wins'] == 78,cfg['wins']
    cfg['observations'] = observations(SPEC,dict(archives=(0,6),panel=(0,128),anchor=(0,128),
                               batch=(0,6),causal=(0,6),identity=(0,4),rankings=(0,4)))
    print('Dense control wins',cfg['wins'],'maximum batch difference',max(cfg['batch_error'].values()),
          'cross-device drift',cfg['device_check'])


@torch.inference_mode()
def main(mode,out,*args):
    torch.cuda.set_per_process_memory_fraction(.36)
    torch.set_float32_matmul_precision('highest')
    assert not torch.backends.cuda.matmul.allow_tf32
    assert load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    out.mkdir(parents=True,exist_ok=True)
    cfg,model,anchor,raw = panel.inputs(*args)
    original = vector(model)
    cfg.update(spec_sha256=digest(SPEC),order=panel.ORDER,seed=scores.SEED,batch=reader.BATCH)
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in MODULES})
    setup = out/'setup.json'
    if mode == 'preflight':
        qualify(model,anchor,raw,args[2],cfg)
        assert torch.equal(vector(model),original)
        write(setup,cfg)
        return
    prev = load(setup)
    assert all(prev[k] == v for k,v in cfg.items()) and prev['wins'] == 78
    assert all(x['value'] == 0 for x in prev['observations'])
    verify = mode == 'verify'
    for phase in reader.SCOPES:
        for k in reader.ALL:
            raw[phase+k] = reader.query(model,raw[phase+'Text'],raw[phase+'Q'],k,verify)
            print('Priced',phase,k,flush=True)
    results = {k:scores.outcomes(raw,k) for k in reader.SCOPES}
    assert results['Lead']['table']['Full']['wins'] == prev['wins']
    assert torch.equal(original,vector(model))
    store = out/'names.npz'
    if verify:
        with np.load(store) as data:
            assert set(data.files) == set(raw)
            for k,v in raw.items():
                eq(data[k],v,strict=True)
    else:
        with store.open('xb') as handle:
            np.savez(handle,**raw)
    calls = len(reader.ALL)*2*128*2
    work = dict(prompts=calls,positions=calls*4096,head_queries=calls*4096*16,
                readouts=calls,logits=calls*10000,per_query=reader.counts())
    summary = dict(placements=results,setup=digest(setup),raw=digest(store),work=work,
                   decision=results['Lead']['decision'])
    if verify:
        assert summary == load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),summary)
    print('Held identities',summary['decision'],'Gap eligible',results['Gap']['eligible'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
