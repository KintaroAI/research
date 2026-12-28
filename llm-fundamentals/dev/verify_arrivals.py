"""F135. Reconstruct all three paths with the F128 and F131 auditors."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

import verify_first_play as start
import verify_twice as twice
from verify_protect import archive, digest, identical, read, load, fingerprint
from verify_quiet import OPENING, STEPS as QUIET_STEPS


def common_points():
    both = sorted(set(QUIET_STEPS).intersection(twice.v.points('Fresh')))
    assert both == [4068,12260,16384]
    return both


def label_window(flags):
    # The F125 auditor takes the original 8192 mix and 4096 story labels.
    # All 4124 return predictions are evaluated independently through END.
    assert flags.shape == (16384,) and flags.dtype == bool
    assert flags.sum() == 2048 and flags[4068:12260].sum() == 2048
    return flags[4068:4068+12288]


def check(prior,pairs,root):
    twice.teach.pin(pairs/'data.json','f77ac015bb685f93c4758b6fd0c7b0b00d84fb92ea4941b426b4790ff94273a3')
    original = archive(prior/'data.npz')
    assert {k:digest(v) for k,v in original.items()}==start.PINS
    verified = read(pairs/'summary.json')['cases']
    pins = read(pairs/'data.json')['hashes']
    cases,versions = {},set()
    for i in range(12):
        name,seed = f'{i:02}',f'0{2+i%2}'
        trial = root/name
        folder = trial/seed/'Fresh'
        data = archive(trial/'data.npz')
        assert set(data)=={'Fresh','tests'}
        identical(data['tests'],original['tests'],'tests')
        key,other = name+'-Gradual',name+'-Plain'
        plain = np.load(pairs/(other+'.npy'))
        assert digest(data['Fresh'])==pins[key] and digest(plain)==pins[other]
        flags = np.any(data['Fresh']!=plain,axis=1)
        labels = data['fresh_labels'] = label_window(flags)
        first = int(np.flatnonzero(flags)[0]+1)
        control = twice.crossing(np.load(pairs/other/'loss.npy'))
        assert control==verified[other]['twice']
        m,o = OPENING[seed]
        snap = fingerprint(load(start.origin(prior,seed)/'00000.pt'))
        assert snap==dict(models=[m],optimizers=[o],steps=[32768])
        opening = twice.teach.one(snap,0)
        arms = {}
        for arm in ('Single','Permanent'):
            arms[arm],state = start.inspect(folder/arm,seed,'Fresh',arm,data,versions,opening)
            if arm=='Single':
                identical(np.load(pairs/key/'loss.npy'),state['raw'][:,:,0],key)
                for n in common_points():
                    file = f'{n:05}.pt'
                    assert fingerprint(load(folder/arm/file))==fingerprint(load(pairs/key/file))
        arms['Twice'],_ = twice.trajectory(folder/'Twice',seed,'Fresh',data['Fresh'],
                                           data['tests'],labels,folder/'Single',versions)
        t = arms['Twice']['trigger']
        assert t==verified[key]['twice']
        # No Rolling baseline. Its optional comparison is disabled in the F131 audit.
        g = twice.judge(dict(arms,Rolling=arms['Single']),4068,first,control,False)
        assert g.pop('rolling')
        g['performance'] = all(g[k] for k in ('acquire','retain','story','single','permanent'))
        g['cheaper'] = arms['Twice']['cost']['targets']<arms['Permanent']['cost']['targets']
        assert g['passed']==(g['timely'] and g['performance'] and g['cheaper'])
        cases[name] = dict(offset=4068,seed=2702+i%2,first=first,early=int(labels[:128].sum()),
                           control=control,snapshot=twice.v.backup(t) if t else None,arms=arms,gates=g)
        print(name,'verified',t,control,g)
    assert len(versions)==1
    expected = dict(cases=cases,success=sum(int(v['gates']['passed']) for v in cases.values()),
                    performance=sum(int(v['gates']['performance']) for v in cases.values()))
    report = read(root/'summary.json')
    twice.teach.progress.exact_fields(report,expected,'live')
    assert (root/'comparison.html').read_text().count('const src='+json.dumps(report,allow_nan=False))==1
    print('Verified both baselines, 12 deployments, common F133 forecasts and checkpoints, all scores and viewer.')


def compare(a,b):
    def paths(d):
        return {f.relative_to(d) for f in d.rglob('*') if f.is_file()}
    assert paths(a)==paths(b)
    for f in sorted(paths(a)):
        x,y = a/f,b/f
        if f.suffix=='.pt':
            assert fingerprint(load(x))==fingerprint(load(y)),f
        elif f.suffix=='.npz':
            u,v = archive(x),archive(y)
            assert set(u)==set(v)
            for k in u:
                identical(u[k],v[k],str(f))
        elif f.name=='state.json':
            u,v = read(x),read(y)
            u.pop('source')
            v.pop('source')
            assert u==v
        else:
            assert x.read_bytes()==y.read_bytes(),f
    print('Repeated all 36 fits exactly in arrays, logical states, alarms, assignments and scores.')


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    torch.set_num_threads(1)
    if sys.argv[1]=='--compare':
        compare(*map(Path,sys.argv[2:]))
    else:
        check(*map(Path,sys.argv[1:]))
