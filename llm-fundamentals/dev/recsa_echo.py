"""F569. Predict by bounded exact continuations from the same online stream."""
from pathlib import Path
import sys
import subprocess
import numpy as np
from recsa_tape_data import streams,SIZES,START
from recsa_echo_index import CODE,apply,compile_cpp
from recsa_echo_score import report
from recsa_mining import save
from subword_common import HERE,load,write,digest,observations

SPEC=HERE.parent/'tasks/00557-recsa-echo.json'
FILES=('recsa_echo recsa_echo_score recsa_echo_index audit569 test_recsa_echo '
       'recsa_tape_data recsa_tape_score recsa_mining subword_common audit257').split()


def sources(root):
    data,info=streams(root,False)
    old=root/'exp_00567/001_tape'
    prev=load(old/'verified.json')
    setup=load(old/'setup.json')
    assert prev==load(old/'scores.json') and prev['setup']==digest(old/'setup.json')
    assert all(setup['streams'][k]==v for k,v in info.items())
    prices={}
    for tag,n in SIZES.items():
        filename=old/(tag+'.npz')
        assert prev['files'][tag]==digest(filename)
        with np.load(filename) as f:
            np.testing.assert_array_equal(f['target'].ravel(),data[tag][START:START+512*n])
            prices[tag]={k:f[k].ravel() for k in ('Local512','Local','History')}
            for k,x in prices[tag].items():
                assert abs(x.mean()-prev['results'][tag]['table'][k]['cost'])<1.e-10
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    cfg=dict(spec_sha256=digest(SPEC),code={k:digest(HERE/(k+'.py')) for k in FILES},
             cpp=digest(CODE),f567=digest(old/'verified.json'),sources=info,
             compiler=subprocess.check_output(['g++','-dumpfullversion'],text=True).strip())
    return data,prices,cfg


def main(mode,out,root):
    out.mkdir(exist_ok=True,parents=True)
    data,prices,cfg=sources(root)
    lib=compile_cpp()
    path=out/'setup.json'
    if mode=='preflight':
        from test_recsa_echo import tests
        tests()
        cfg['observations']=observations(SPEC,dict(anchors=(0,2),timing=(0,32),
                                       forecast=(0,4),scores=(0,12)))
        write(path,cfg)
        print('F569 frozen prices, synthetic controls and timing passed')
        return
    prior=load(path)
    assert all(prior[k]==v for k,v in cfg.items()) and all(r['value']==0 for r in prior['observations'])
    verify=mode=='verify'
    result=dict(setup=digest(path),files={},results={})
    for name,x in data.items():
        raw=apply(lib,x,START,prices[name])
        row=report(name,raw,prices[name])
        result['results'][name]=row
        result['files'][name]=save(out/(name+'.npz'),raw,verify)
        print(name,row['decision'],row['ci'])
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:4]))
