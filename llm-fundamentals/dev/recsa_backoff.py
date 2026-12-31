"""F570. Add vocabulary and previous-ID adaptation before phrase voting."""
from pathlib import Path
import sys
import numpy as np
from subword_common import HERE,load,digest,write,observations
from recsa_echo import sources,compile_cpp,CODE,save
from recsa_backoff_data import build
from recsa_backoff_score import summarize

SPEC=HERE.parent/'tasks/00558-recsa-backoff.json'
EXTRA=('recsa_backoff','recsa_backoff_data','recsa_backoff_score','audit570','test_recsa_backoff')


def main(mode,out,root):
    out.mkdir(exist_ok=True,parents=True)
    path=out/'setup.json'
    data,prices,cfg=sources(root)
    prev=root/'exp_00569/001_echo'
    anchor=load(prev/'verified.json')
    assert anchor==load(prev/'scores.json') and anchor['setup']==digest(prev/'setup.json')
    assert digest(CODE)==load(prev/'setup.json')['cpp']
    assert cfg['f567']==load(prev/'setup.json')['f567']
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    base=root/'exp_00257/001_corpus'
    assert digest(base/'pieces.json')==load(base/'setup.json')['artifacts']['pieces.json']
    pieces=list(map(bytes.fromhex,load(base/'pieces.json')))
    cfg.update(spec_sha256=digest(SPEC),f569=digest(prev/'verified.json'))
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in EXTRA})
    lib=compile_cpp()
    for tag,h in anchor['files'].items():
        assert digest(prev/(tag+'.npz'))==h
    if mode=='preflight':
        from test_recsa_backoff import tests
        tests()
        cfg['observations']=observations(SPEC,dict(source=(0,2),timing=(0,16),
                                      categories=(0,8),positive=(0,2),decision=(0,12)))
        write(path,cfg)
        print('F570 archived prices, timing and annotations passed')
        return
    verify=mode=='verify'
    old=load(path)
    assert all(old[k]==v for k,v in cfg.items()) and all(x['value']==0 for x in old['observations'])
    result=dict(files={},setup=digest(path),scores={})
    for tag,x in data.items():
        with np.load(prev/(tag+'.npz')) as f:
            r=build(lib,x,32768,prices[tag]['Local512'],f['LongEvents'],pieces,tag=='Plays')
            np.testing.assert_array_equal(f['Long'],r['Long'])
        stats=summarize(tag,r)
        result['scores'][tag]=stats
        result['files'][tag]=save(out/(tag+'.npz'),r,verify)
        print(tag,stats['All']['decision'],stats['Whole']['decision'],stats['All']['mean'])
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:4]))
