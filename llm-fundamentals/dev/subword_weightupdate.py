"""F401. Matched changes to initial and subsequent weights on F395's held-out costs."""
from pathlib import Path
import sys
import numpy as np

from audit257 import digest,load
from audit329 import arrays
from subword_common import observations,write
import audit395
import weightupdate_probe as probe

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00389-subword-weightupdate.json'
CODE = ('subword_weightupdate','weightupdate_probe','test_subword_weightupdate','audit401',
        'audit257','audit329','subword_common','audit395')
PIN = 'c625ffc35f62a934ffa6fdb6309426837f4237dc003eb87e98b4a9cf2bb634ba'
eq = np.testing.assert_array_equal


def inputs(root,qualify):
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    folder = root/'exp_00395/001_streammix'
    assert digest(folder/'verified.json')==PIN
    old,source,data = audit395.validate(folder,root)
    spec = load(folder/'setup.json')
    full = load(source/'setup.json')
    assert full['frozen'][0]==load(root/'exp_00392/001_donor/setup.json')['reader']
    for k,h in full['code'].items():
        assert digest(HERE/(k+'.py'))==h
    if qualify:
        audit395.recover(source,data)
    cfg = dict(f395=PIN,f389=spec['pins']['389'],reader=full['frozen'][0],
               spec_sha256=digest(SPEC),numpy=np.__version__,
               code={k:digest(HERE/(k+'.py')) for k in CODE})
    return cfg,old,data


def earlier(data,old):
    eq(data['query'],np.tile(np.arange(3840),(3,2,1)))
    eq(data['gap'].ravel(),np.repeat([0,32,96],7680))
    eq(data['missing'],np.tile(np.array([[False],[True]]),(3,1,3840)))
    a = data['suffix']
    assert a.shape==(3,2,3840,32)
    for tag in probe.ROUTES:
        b,accept = data[tag+'-forced'],data[tag+'-accept']
        for rule in probe.PRIORS:
            fixed = probe.mixture(a[...,:1],b[...,:1],accept,rule,'Fixed')
            update = probe.mixture(a[...,:1],b[...,:1],accept,rule,'Update')
            eq(fixed[0],update[0])
            eq(fixed[1],update[1])
            for j,g in enumerate(probe.GAPS):
                label = 'Half' if rule=='Accepted' else 'Soft'
                expected = old['gaps'][str(g)]['methods'][tag+label]['positions']
                assert probe.positions(accept[j],rule)==expected
        for name,rule,policy in [('Half','Accepted','Fixed'),('Soft','Calibrated','Update')]:
            score,weight = probe.mixture(a,b,accept,rule,policy)
            eq(score,data[tag+name])
            eq(weight,data['w'+tag+name])
    print('F395 Soft and Half reproduced for Tree and Rare. First steps match for all three starts.')


def main(mode,out,root):
    assert mode in ('preflight','run','verify')
    pilot = mode=='preflight'
    cfg,old,data = inputs(root,pilot)
    if pilot:
        out.mkdir(exist_ok=True,parents=True)
        earlier(data,old)
        gates = dict(archives=2,stories=3840,queries=23040,prior=4,first=6,causality=3,
                     sequence=3,positions=6,decision=probe.controls())
        cfg.update(observations=observations(SPEC,{k:(0,x) for k,x in gates.items()}))
        write(out/'setup.json',cfg)
        return
    setup = load(out/'setup.json')
    assert all(v['value']==0 for v in setup.pop('observations')) and setup==cfg
    predictions = {}
    for tag in probe.ROUTES:
        for rule in probe.PRIORS:
            values = probe.pair(data,tag,rule)
            predictions.update({tag+rule+k:v for k,v in values.items()})
    scores = probe.summarize(data,predictions)
    dest = out/'predictions.npz'
    if mode=='run':
        with dest.open('xb') as f:
            np.savez(f,**predictions)
    else:
        stored = arrays(dest)
        assert set(stored)==set(predictions)
        for k,v in predictions.items():
            eq(stored[k],v,strict=True)
    scores.update(setup=digest(out/'setup.json'),raw={'predictions':digest(dest)})
    if mode=='run':
        write(out/'scores.json',scores)
    else:
        assert scores==load(out/'scores.json')
        write(out/'verified.json',scores)
    print('Decision',scores['decision'])
    for g,row in scores['gaps'].items():
        print(g,row['status'],row['Tree']['effects']['Calibrated'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==4
    main(sys.argv[1],*map(Path,sys.argv[2:]))
