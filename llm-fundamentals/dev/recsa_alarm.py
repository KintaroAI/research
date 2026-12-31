"""F581. Causal alternatives to waiting for cumulative local evidence."""
from pathlib import Path
import sys,subprocess
import numpy as np
from subword_common import HERE,load,write,observations,digest
from recsa_mining import save
from recsa_echo_index import compile_cpp
from recsa_alarm_data import bindings,evaluate
from recsa_alarm_score import collect,scores,TRIPLE

SPEC=HERE.parent/'tasks/00569-recsa-alarm.json'
FILES=('recsa_alarm recsa_alarm_data recsa_alarm_score test_recsa_alarm audit581 recsa_echo_index '
       'recsa_defer_data recsa_defer_score recsa_phase_score recsa_permute_score recsa_mining '
       'recsa_nested_mix recsa_lookback_policy subword_common audit257 audit569 audit574 audit575').split()


def main(mode,out,root):
    out.mkdir(parents=True,exist_ok=True)
    src,cfg=bindings(root)
    cfg.update(spec_sha256=digest(SPEC),code={k:digest(HERE/(k+'.py')) for k in FILES},
               compiler=subprocess.check_output(['g++','-dumpfullversion'],text=True).strip())
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    path=out/'setup.json'
    lib=compile_cpp()
    if mode=='preflight':
        from test_recsa_alarm import tests
        tests()
        for tag in TRIPLE:
            with np.load(src/(tag+'.npz')) as f:
                r={k:f[k][:32] for k in ('Anchor','Four','Original','Never','FullVotes',
                                         'FourCalls','NeverCalls','OriginalCalls')}
                r.update({k:f[k][:128] for k in ('Local','Local96','Local512','V96','V512',
                                                  'Tree','History_calls')})
                evaluate(lib,r,True)
        cfg['observations']=observations(SPEC,dict(archives=(0,4),timing=(0,16),
                                                   positive=(0,8),checks=(0,4)))
        write(path,cfg)
        print('F581 previous forecasts, release clocks and bounds passed')
        return
    prior=load(path)
    assert all(prior[k]==v for k,v in cfg.items()) and all(r['value']==0 for r in prior['observations'])
    verify=mode=='verify'
    result=dict(setup=digest(path),files={},table={})
    rows={}
    for tag in TRIPLE:
        r=dict(np.load(src/(tag+'.npz')))
        raw=evaluate(lib,r)
        result['table'][tag],rows[tag]=collect(tag,r,raw)
        arrays={k:y for k,y in raw.items() if k.endswith('Calls') or k=='Suffix'}
        arrays.update({'mean'+k:x for k,x in rows[tag].items()})
        result['files'][tag]=save(out/(tag+'.npz'),arrays,verify)
        print(tag,result['table'][tag]['Suffix'],flush=True)
    result['cases']=scores(rows)
    print({k:v['decision'] for k,v in result['cases'].items()})
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:4]))
