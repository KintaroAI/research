"""Run the original F333 CPU checks and compare undefined means of empty subgroups."""
from pathlib import Path
import sys

import numpy as np

import audit333 as audit
from audit257 import digest,load


def compare(actual,expected,path=()):
    """Only a zero-sized group can have an absent conditional mean."""
    if isinstance(expected,dict):
        assert actual.keys()==expected.keys(),path
        for k in expected:
            compare(actual[k],expected[k],path+(k,))
    elif expected is None or actual is None:
        assert actual is None and expected is None,path
        assert path[-1] in ('opportunity_bits','on_miss_bits'),path
    elif isinstance(expected,str):
        assert actual==expected,path
    else:
        np.testing.assert_allclose(actual,expected,atol=1e-11,rtol=0,equal_nan=False,err_msg=str(path))


def checks():
    compare({'opportunity_bits':None},{'opportunity_bits':None})
    compare({'bits':1.0},{'bits':1.0})
    for key,x,y in [('opportunity_bits',None,1.),('on_miss_bits',0.,None),
                    ('bits',None,None),('bits',1.,1.01)]:
        try:
            compare({key:x},{key:y})
        except AssertionError:
            continue
        raise AssertionError('comparison accepted a damaged table')


def main(out,data,cache):
    checks()
    cfg=load(out/'setup.json')
    result=load(out/'verified.json')
    assert result==load(out/'scores.json') and digest(out/'setup.json')==result['setup']
    assert cfg['spec_sha256']==digest(audit.SPEC) and cfg['source']==digest(out/'source.json')
    # All previously recorded code, including the original verifier, remains pinned.
    for name,h in cfg['code'].items():
        assert digest(audit.HERE/(name+'.py'))==h
    for name,h in result['raw'].items():
        assert digest(out/(name+'.npz'))==h
    times=load(out/'timings.json')
    assert 0<times['memory']<8*1024**3
    assert len(times['reader']['fixed'])==32 and min(times['reader']['fixed'])>0
    assert min(times['clock'].values())>0 and min(times['index'].values())>0
    assert cfg['pilot']['opportunities']>=16 and cfg['pilot']['within_gain']>=.1
    assert cfg['pilot']['recent']<np.log2(10000)
    spec=load(audit.SPEC)
    gates=spec['input']+spec['control']+spec['measurement']
    for gate,row in zip(gates,cfg['observations'],strict=True):
        assert gate['group']==row['group'] and gate['metric']==row['metric']=='errors'
        assert gate['op']=='==' and row['count']>=gate['min_count'] and gate['limit']==row['value']==0
    assert audit.qualify(out,data,cache)==cfg['qualification']
    p=audit.paths(data)
    assert cfg['frozen']==load(p[329]/'setup.json')['frozen']
    masks=audit.vocab_masks(p[257])
    conditional,paired=audit.short_tests(out,p,masks)
    compare(result['conditional'],conditional)
    compare(result['paired'],paired)
    observed=audit.natural(out,masks)
    for row in observed['sweep'].values():
        for arm in row['arms'].values():
            assert (arm['opportunity_bits'] is None)==(row['opportunities']==0)
            if 'on_miss_bits' in arm:
                assert (arm['on_miss_bits'] is None)==(row['misses']==0)
    compare(result['natural'],observed)
    assert result['decision']==observed['decision']
    print('F333 CPU recount includes empty subgroups, source',digest(Path(__file__)))
    print('F333 data, inverted lookup, decisions, transfers and intervals agree',result['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    main(*map(Path,sys.argv[1:]))
