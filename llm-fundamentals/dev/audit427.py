"""F427. Independent recount using saved arrays and every training log."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from audit415 import read
from audit420 import effect


def audit(out,first,base):
    report = load(out/'verified.json')
    assert report==load(out/'scores.json')
    setup = load(out/'setup.json')
    assert digest(out/'setup.json')==report['setup']
    assert setup['f415']==digest(first/'verified.json')
    assert setup['f420']==digest(base/'verified.json')
    left = np.load(base/'Learned-train.npz')
    ref,loss = {},{}
    for name in ('Dense','Search','Near2','Near4','Early4'):
        prior = name in ('Dense','Search')
        folder = base if prior else out/name
        label = 'Dense' if name=='Dense' else 'Learned'
        row = report[name]
        ref[name] = read(folder,label,row)
        loss[name] = np.load(folder/(label+'.npz'))['cost']
        path = folder/f'{label}-train.npz'
        assert digest(path)==row['log']
        t = np.load(path)
        assert t['steps'].shape==(800,2) and np.isfinite(t['steps']).all()
        for field in ('rows','rate'):
            np.testing.assert_array_equal(left[field],t[field])
        assert [digest(folder/f'{label}-{i}.pt') for i in (100,400,800)]==row['checkpoints']
        np.testing.assert_array_equal(row['validation'],t['bits'])
        if name!='Dense':
            np.testing.assert_array_equal(np.load(folder/f'{label}.npz')['counts'],
                                          np.load(base/'Learned.npz')['counts'])
    for name in ('Near4','Near2','Early4'):
        current = report[name]
        for other in ('Dense','Search','Early4'):
            effect(ref[name],ref[other],current['vs'+other])
        gain = loss['Search']-loss[name]
        np.testing.assert_allclose([gain[:,j::8].mean() for j in range(8)],current['gain']['offset'])
        np.testing.assert_allclose(gain[:,255:].mean(),current['gain']['long'])
        wins,cost = ref[name]
        hits = wins[:128].sum()>=80 and wins[128:256].sum()>=80 and wins[256:].sum()>=128
        assert (hits and 10*wins.sum()>=9*ref['Dense'][0].sum() and
                cost.mean()<=ref['Dense'][1].mean()+.02)==current['qualified']
        if name=='Early4':
            continue
        keep = 100*wins.sum()>=95*ref['Search'][0].sum()
        good = min(current[k][1][1] for k in ('vsEarly4','vsSearch'))>0
        result = 'success' if good else 'inconclusive'
        if not hits or not keep or gain.mean()<.02 or loss['Early4'].mean()<=cost.mean():
            result = 'negative'
        assert result==current['decision']
    assert report['decision']==report['Near4']['decision']
    print('CPU recount agrees on exposure, name and text decisions, nine comparisons and offsets.')


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
