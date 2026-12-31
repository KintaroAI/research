"""F556. Replay archived causal F554 expert distributions at observed continuations."""
from pathlib import Path
import sys
import numpy as np
from recsa_nested_mix import mix,build,summary
from subword_common import load,write,observations,digest,HERE
from recsa_mining import save

SPEC=HERE.parent/'tasks/00544-recsa-nested.json'
CODES=['recsa_nested','recsa_nested_mix','test_recsa_nested','audit556',
       'subword_common','audit257','recsa_mining']


def run(mode,out,root):
    out.mkdir(exist_ok=True,parents=True)
    src=root/'exp_00554/001_reconnect'
    r=load(src/'verified.json')
    assert r==load(src/'scores.json') and digest(src/'setup.json')==r['setup']
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    setup=dict(code={k:digest(HERE/(k+'.py')) for k in CODES},f554=digest(src/'verified.json'),
               spec_sha256=digest(SPEC),numpy=np.__version__)
    data={}
    for name,sha in r['files'].items():
        file=src/(name+'.npz')
        assert digest(file)==sha
        with np.load(file) as base:
            prices=data[name]={k:base[k] for k in ('Local512','Local32','Local96','Tree','Far','Adjacent')}
            assert all(v.shape==(2048,128) and np.isfinite(v).all() for v in prices.values())
            for k in ('Tree','Far','Adjacent'):
                for label,n in [('Reset',32),('Carry',128)]:
                    expected,_=mix(prices['Local512'],prices[k],.5,n)
                    np.testing.assert_array_equal(expected,base[label+k])
    path=out/'setup.json'
    if mode=='preflight':
        from test_recsa_nested import tests
        tests()
        setup['observations']=observations(SPEC,dict(archives=(0,3),originals=(0,6144),
                      causal=(0,128),decisions=(0,13)))
        write(path,setup)
        print('F556 recovered all previous mixtures at all 786432 positions.')
        return
    cfg=load(path)
    assert all(cfg[k]==v for k,v in setup.items()) and all(x['value']==0 for x in cfg['observations'])
    raw={k:build(v) for k,v in data.items()}
    report=summary(data,raw)
    verify=mode=='verify'
    report.update(setup=digest(path),files={k:save(out/(k+'.npz'),v,verify) for k,v in raw.items()})
    print(report['decision'],report['ci'])
    if verify:
        assert report==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),report)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    run(sys.argv[1],*map(Path,sys.argv[2:]))
