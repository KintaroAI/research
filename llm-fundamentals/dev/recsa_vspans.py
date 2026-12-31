"""F572. Reuse the verified F564 prices, with the same literal memory on either side."""
from pathlib import Path
import sys,subprocess
import numpy as np
from recsa_echo_index import compile_cpp,CODE
from recsa_phase_data import timeline,END,GROUPS,eq
from recsa_phase_score import crop
from recsa_vspans_score import apply,describe,measures
from subword_common import HERE,digest,load,write,observations
from recsa_mining import save

SPEC=HERE.parent/'tasks/00560-recsa-vspans.json'
FILES=('recsa_vspans recsa_vspans_score recsa_echo_index recsa_phase_score recsa_phase_data '
       'recsa_mining subword_common test_recsa_vspans audit257 audit569 audit572').split()


def sources(root):
    cfg=dict(spec_sha256=digest(SPEC),cpp=digest(CODE),code={k:digest(HERE/(k+'.py')) for k in FILES},
             compiler=subprocess.check_output(['g++','-dumpfullversion'],text=True).strip())
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    base=root/'exp_00558/001_protected'
    clock=root/'exp_00564/001_phase'
    old=root/'exp_00569/001_echo'
    for path,key in [(base,'f558'),(clock,'f564'),(old,'f569')]:
        result=load(path/'verified.json')
        assert result==load(path/'scores.json') and result['setup']==digest(path/'setup.json')
        cfg[key]=digest(path/'verified.json')
    setup=load(clock/'setup.json')
    assert cfg['cpp']==load(old/'setup.json')['cpp'] and cfg['f558']==setup['f558']
    assert load(base/'source.json')['panel']==digest(base/'panel.npz')
    assert setup['source']==digest(base/'source.json')
    assert digest(base/'rows.json')==load(base/'source.json')['rows']
    panel=dict(np.load(base/'panel.npz'))
    data,end,left=timeline(panel,root,cfg)
    assert cfg['append']==setup['append']
    ref=load(clock/'verified.json')
    end,left=end[128:],left[128:]
    rows={}
    for tag in GROUPS:
        path=clock/(tag+'.npz')
        assert digest(path)==ref['files'][tag]
        words=data[tag][128:]
        with np.load(path) as raw:
            eq(raw['end'],end)
            eq(raw['left'],left)
            eq(crop(words,END-end,512),raw['target'])
            prices=[raw[k].reshape(-1,512) for k in ('Local','History')]
            for k,y in zip(('Local','History'),prices):
                m=ref['table'][tag]['ending'][k]
                assert abs(crop(y,end-128).mean()-m)<1.e-10
            rows[tag]=(words,END-end,*prices)
    return rows,end,cfg


def main(mode,out,root):
    out.mkdir(parents=True,exist_ok=True)
    path=out/'setup.json'
    rows,end,cfg=sources(root)
    if mode=='preflight':
        from test_recsa_vspans import tests
        tests()
        cfg['observations']=observations(SPEC,dict(source=(0,3),timing=(0,24),
                                                   positive=(0,2),decision=(0,8)))
        write(path,cfg)
        print('F572 all clocks, prices, priors and controls passed')
        return
    prior=load(path)
    assert all(prior[k]==v for k,v in cfg.items()) and all(r['value']==0 for r in prior['observations'])
    verify=mode=='verify'
    lib=compile_cpp()
    result=dict(setup=digest(path),files={},table={})
    ends={}
    for tag,values in rows.items():
        raw=apply(lib,*values)
        result['files'][tag]=save(out/(tag+'.npz'),raw,verify)
        result['table'][tag],ends[tag]=describe(raw,end)
        print(tag,result['table'][tag],flush=True)
    result.update(measures(ends))
    print(result['decision'],result['extra'],result['ci'])
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:4]))
