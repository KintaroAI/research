"""Recount F433 from checkpoints, training logs and paired prompts."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from audit415 import read


def audit(out,f415,f423,f420):
    report = load(out/'verified.json')
    assert report==load(out/'scores.json')
    assert report['setup']==digest(out/'setup.json') and report['warmup']==digest(out/'warmup.json')
    for k,v in [('f415',f415),('f423',f423),('f420',f420)]:
        assert load(out/'setup.json')[k]==digest(v/'verified.json')
    old = load(f420/'verified.json')['Learned']
    w,b = read(f420,'Learned',old)
    ref = np.load(f420/'Learned-train.npz')
    passed = []
    for i,row in enumerate(report['runs']):
        path = out/f'pass{i}'
        wins,cost = read(path,'Learned',row)
        run = path/'Learned-train.npz'
        log = np.load(run)
        assert row['log']==digest(run) and row['seconds']==log['seconds'] and row['peak']==log['peak']
        assert [digest(path/f'Learned-{n}.pt') for n in (100,400,800)]==row['checkpoints']
        assert np.isfinite(log['steps']).all() and log['steps'].shape==(800,2)
        for name in ('rows','rate'):
            np.testing.assert_array_equal(log[name],ref[name])
        np.testing.assert_array_equal(log['bits'],row['validation'])
        valid = abs(wins.sum()-w.sum())*20<=w.sum() and abs(cost.mean()-b.mean())<=.02
        valid &= np.max(abs(log['bits']-ref['bits']))<=.05
        assert row['fidelity']==valid and (i or len(report['runs'])==1+int(valid))
        speed = ref['seconds']/log['seconds']
        mem = log['peak']/ref['peak']
        assert speed==row['speed'] and mem==row['fraction']
        assert row['passed']==(valid and speed>=2 and mem<=.7)
        passed.append(row['passed'])
    assert len(passed) in (1,2) and report['decision']==['negative','inconclusive','success'][sum(passed)]
    print('CPU agrees on schedules, weights, both costs, name counts and decision.')


if __name__=='__main__':
    audit(*map(Path,sys.argv[1:]))
