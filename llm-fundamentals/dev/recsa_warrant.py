"""F574. Start each 512-step clock with most probability on short memory."""
from pathlib import Path
import sys,subprocess
import numpy as np
from subword_common import HERE,digest,load,observations,write
from recsa_echo_index import compile_cpp,CODE
from recsa_mining import save
from recsa_warrant_data import streams,forecasts,bind
from recsa_warrant_score import summary,measures

SPEC=HERE.parent/'tasks/00562-recsa-warrant.json'
FILES=('recsa_warrant recsa_warrant_data recsa_warrant_score recsa_echo_index recsa_nested_mix '
       'recsa_tape_score recsa_phase_score audit257 audit569 audit572 audit574 '
       'recsa_mining subword_common test_recsa_warrant').split()


def main(mode,out,root):
    out.mkdir(parents=True,exist_ok=True)
    cfg=bind(root)
    cfg.update(spec_sha256=digest(SPEC),cpp=digest(CODE),code={k:digest(HERE/(k+'.py')) for k in FILES},
               compiler=subprocess.check_output(['g++','-dumpfullversion'],text=True).strip())
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    path=out/'setup.json'
    if mode=='preflight':
        from test_recsa_warrant import tests
        tests()
        counts={k:len(end) for k,_,_,_,end,_ in streams(root)}
        assert sorted(counts.values())==[704,2048,2048,2048,2048]
        cfg['observations']=observations(SPEC,dict(archives=(0,5),timing=(0,16),
                                                   bounds=(0,4),criteria=(0,8)))
        write(path,cfg)
        print('F574 bindings, priors, pre-update weights, clock and comparisons passed')
        return
    prior=load(path)
    assert all(prior[k]==v for k,v in cfg.items()) and all(r['value']==0 for r in prior['observations'])
    verify=mode=='verify'
    result=dict(setup=digest(path),files={},table={})
    rows={}
    lib=compile_cpp()
    for tag,data,small,full,end,refs in streams(root):
        raw=forecasts(lib,data,small,full,refs)
        result['table'][tag],rows[tag]=summary(tag,raw,end)
        arrays={k:raw[k] for k in ('Guard','GuardCopy','Anchor','Weight')}
        arrays.update({'mean'+k:a for k,a in rows[tag].items()})
        result['files'][tag]=save(out/(tag+'.npz'),arrays,verify)
        print(tag,result['table'][tag],flush=True)
    result.update(measures(rows))
    print({k:v['decision'] for k,v in result['cases'].items()},result['controls'])
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:4]))
