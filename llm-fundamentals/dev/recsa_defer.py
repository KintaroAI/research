"""F575. Only trust the retrieval call when prior local evidence supports it."""
from pathlib import Path
import subprocess,sys
from recsa_echo_index import compile_cpp,CODE
from recsa_mining import save
from recsa_defer_data import bindings,source,predict,NAMES
from recsa_defer_score import process,score
from subword_common import HERE,digest,load,write,observations

SPEC=HERE.parent/'tasks/00563-recsa-defer.json'
FILES=('recsa_defer recsa_defer_data recsa_defer_score recsa_warrant_data '
       'recsa_echo_index recsa_mining recsa_nested_mix recsa_phase_score recsa_lookback_policy '
       'recsa_tape_score subword_common audit257 audit569 audit574 test_recsa_defer audit575').split()


def main(mode,out,root):
    out.mkdir(parents=True,exist_ok=True)
    cfg=bindings(root)
    cfg.update(spec_sha256=digest(SPEC),cpp=digest(CODE),code={k:digest(HERE/(k+'.py')) for k in FILES},
               compiler=subprocess.check_output(['g++','-dumpfullversion'],text=True).strip())
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    lib=compile_cpp()
    path=out/'setup.json'
    if mode=='preflight':
        from test_recsa_defer import tests
        tests()
        for tag,data,small,full,end,refs in source(root):
            def cut(d):
                return {k:x.reshape(len(end),-1)[:4].reshape(-1,x.shape[-1]) for k,x in d.items()}
            predict(lib,cut(data),small[:4],full[:4],cut(refs),True)
        cfg['observations']=observations(SPEC,dict(archives=(0,5),timing=(0,16),
                                                  bounds=(0,4),criteria=(0,8)))
        write(path,cfg)
        print('F575 bindings, anchors and original and no-call paths passed')
        return
    prior=load(path)
    assert all(prior[k]==v for k,v in cfg.items()) and all(r['value']==0 for r in prior['observations'])
    verify=mode=='verify'
    result=dict(setup=digest(path),files={},table={})
    rows={}
    for tag,data,small,full,end,refs in source(root):
        raw=predict(lib,data,small,full,refs)
        result['table'][tag],rows[tag]=process(tag,raw,end)
        arrays={k:raw[k] for k in ('Four',*[v+'Calls' for v in NAMES])}
        arrays.update({'mean'+k:x for k,x in rows[tag].items()})
        result['files'][tag]=save(out/(tag+'.npz'),arrays,verify)
        print(tag,result['table'][tag]['Four'],flush=True)
    result['cases']=score(rows)
    print({k:(v['decision'],v['strict']) for k,v in result['cases'].items()})
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:4]))
