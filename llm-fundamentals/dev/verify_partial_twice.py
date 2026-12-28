"""F134. Reconstruct all F132 references, both partial states, scores and decisions.

No imports from the F134 runner, detector or scorer. Use PRIOR OUT, then
--compare OUT REPEAT after independent audits of the two runs.
"""
from pathlib import Path
import json
import re
import sys

import numpy as np
import torch

import verify_first_gradual as first
from verify_compact_split import inheritance, chronology, smaller
from verify_first_gradual import start, twice, teach, past
from verify_protect import (archive, digest, fingerprint, identical, load, losses, read,
                            sample, Model)

SEEDS, ARMS = ('02','03'), ('Interface','Late')
TIMES = (0, 4068, 4324, 6116, 12260, 16384)
N = TIMES[-1]
BASE = 'f604b9dea5d7843d0e7d4f8c8f39fa11b15ce980f9349e8132e3bcc25d9ca001'
MATERIAL = 'dd5d9da5c182d51a77423d09be82c789be71cee96b602cba32a97be906502bfb'
INITIAL = {
    '02': (32768, 'ec8e757f52773bf7294e8558482191d51c7d9d1fe5547d977cbe2eac47c690ce',
           'a90779a4d9d03e324b3722d33df8cdeffb5b833c0512527efe7b5a76ffca8b85'),
    '03': (32768, 'f51d454edd8138374bc24c5b1ed09198f1d291118a75b0ae2315f1a81e9577b0',
           '34f8a79292784b414a48fc2366f597fc6c906e6960b788ba55562abd88cd4c29'),
}


def inputs(prior):
    teach.pin(prior/'data.json', MATERIAL)
    teach.pin(prior/'summary.json', BASE)
    data = archive(prior/'data.npz')
    assert {k:digest(x) for k,x in data.items()} == read(prior/'data.json')['sha256']
    changed = (data['Fresh'] != data['Control']).any(axis=1)
    np.testing.assert_array_equal(np.flatnonzero(changed), 4068+np.flatnonzero(data['fresh_labels']))
    np.testing.assert_array_equal(changed[4068:12260].reshape(8,-1).sum(1),np.arange(32,481,64))
    # F132's verified digest covers the pretraining exclusions. Rescan this stream and probes.
    used = set()
    for row in np.vstack((data['Fresh'], data['tests'])):
        s = bytes(row)
        spans = {s[i:i+48] for i in range(82)}
        assert len(s) == 129 and used.isdisjoint(spans)
        used.update(spans)
    return data


def controls(prior, seed, data):
    """Rescore all four references and check the undisturbed control separately."""
    base = prior/seed/'Fresh'
    versions = set()
    opening = INITIAL[seed]
    quiet, record = start.inspect(prior/seed/'Control'/'Monitor', seed, 'Control', 'Monitor',
                                  data, versions, opening)
    plain = twice.crossing(record['raw'][:,:,0])
    mean = quiet['alerts'].get('Rolling')
    flags = data['fresh_labels']
    onset = int(np.flatnonzero(flags)[0])+4069
    arms = {}
    for name in ('Single','Permanent','Rolling'):
        arms[name], rec = start.inspect(base/name, seed, 'Fresh', name, data, versions, opening)
        if name == 'Single':
            single = rec['raw']
    identical(single[:onset-1], record['raw'][:onset-1], seed+' unchanged rows')
    assert twice.v.scans(single)['Rolling'] == arms['Rolling']['trigger']
    arms['Twice'], writes = twice.trajectory(base/'Twice', seed,'Fresh',data['Fresh'],
                                            data['tests'],flags,base/'Single',versions)
    assert len(versions) == 1
    t = twice.crossing(single[:,:,0])
    assert t == arms['Twice']['trigger'] and t is not None
    detail = first.explain(single, flags, t)
    rolling = twice.v.decisions(dict(arms, Loss=arms['Rolling']), dict(Loss=mean, Rolling=mean),
                                4068)['Rolling']
    if arms['Rolling']['trigger'] is not None and arms['Rolling']['trigger'] < onset:
        rolling.update(timely=False, passed=False, saved=False)
    checks = twice.judge(arms,4068,onset,plain,rolling['passed'])
    case = dict(offset=4068, first=onset, comparison=rolling['passed'], rolling=rolling,
                control=plain, rollingControl=mean, evidence=detail, arms=arms, gates=checks)
    teach.progress.exact_fields(read(prior/'summary.json')['cases'][seed+'/Gradual'], case, seed)
    for a in arms.values():
        a['cost']['weights'] = a['cost']['served_bytes']//12
        a['cost']['probes'] = 1012*128*sum(1+int(a['trigger'] is not None and n>=a['trigger']) for n in TIMES)
    return case, writes


def unroll(raw, writes, reference, t):
    """Use only the unsplit prefix for the alarm. The next decision is the pair's own."""
    assert raw.shape == (N,128,2)
    losses(raw[:,:,0], (N,128))
    assert (raw[:t,:,1] == -1).all()
    losses(raw[t:,:,1], (N-t,128))
    identical(raw[:t+1,:,0], reference[:t+1,:,0], 'common forecasts through first competition')
    assert twice.crossing(raw[:t,:,0]) == t
    expected = np.zeros(N,np.uint8)
    expected[t:] = raw[t:].sum(axis=1,dtype=float).argmin(axis=1)
    identical(writes, expected, 'pre-update full-loss winner')


def audit(prior, out, seed, arm, data, versions):
    path = out/seed/arm
    old = prior/seed/'Fresh'/'Twice'
    info = read(path/'state.json')
    assert (info['seed'],info['arm'],info['keys']) == (seed,arm,smaller.names(arm))
    assert re.fullmatch('[0-9a-f]{40}', info['source'])
    versions.add((info['source'],info['torch']))
    arrays = archive(path/'trace.npz')
    assert set(arrays) == {'online','updates'}
    raw, writes = arrays['online'], arrays['updates']
    meta, hashes = twice.v.manifest(old,seed,'Fresh','Twice')
    t = meta['trigger']
    with np.load(old/'trace.npz') as z:
        unroll(raw,writes,z['online'],t)
    slots = range(0,t,64)
    assert (info['trigger'],info['checks'],info['copies']) == (t,t-256,len(slots))
    assert hashes['saved.pt'] == meta['copies'][str(slots[-1])]
    assert hashes['moving.pt']['steps'] == [32768+t]
    assert hashes['saved.pt']['steps'] == [32768+slots[-1]]
    split = load(path/'split.pt')
    opened, counts = smaller.snapshot(split,arm)
    assert info['counts'] == counts
    inheritance(split,load(path/'partial.pt'),load(old/'moving.pt')[0],load(old/'saved.pt')[0],arm)
    net = Model(200,0).double().eval()
    for j, child in enumerate(split):
        net.load_state_dict(child['model'])
        sample(net,data['Fresh'][t:t+1],raw[t:t+1,:,j],f'first competition {seed} {arm} {j}')
    marks, held, probes = {}, {}, {}
    regions = dict(story=np.arange(506),play=np.arange(506,1012))
    assert {p.name for p in path.glob('*.pt')} == {'split.pt','partial.pt',*(f'{n:05}.pt' for n in TIMES)}
    for n in TIMES:
        file = f'{n:05}.pt'
        state = load(path/file)
        held[n] = losses(np.load(path/f'test_{n:05}.npy'), (1012,128,1+int(n>=t)))
        if n < t:
            marks[n] = fingerprint(state)
            assert marks[n] == hashes[file]
            identical(held[n],np.load(old/f'test_{n:05}.npy'),file+' common probes')
        else:
            marks[n], size = smaller.snapshot(state,arm)
            assert size == counts and marks[n]['fixed'] == opened['fixed']
        probes[str(n)] = past.evaluate(held[n],regions,0 if n>=t else None)
    assert info['fingerprints'] == dict({str(n):m for n,m in marks.items()},split=opened)
    chronology(opened, marks, t, writes, held)
    twice.v.samples(path,None,raw,data['Fresh'],data['tests'],held)
    online = past.evaluate(raw,twice.v.periods('Fresh',data['fresh_labels']),t,writes)
    cost = past.charge(t,np.zeros(N,bool),slots,writes,twice.v.SIZE)
    assert cost['targets'] == np.count_nonzero(raw>=0)
    p = smaller.PRIVATE[arm]
    cost.update(checks=t-256,workspace_bytes=12*(562176+p),served_bytes=4*(562176+5*p),
                weights=562176+p,probes=sum(x.size for x in held.values()))
    return dict(trigger=t, online=online, probes=probes, cost=cost), writes


def decide(case, candidate, writes, original):
    arms = case['arms']
    ref = arms['Twice']
    checks = twice.judge(dict(arms,Twice=candidate),4068,case['first'],case['control'],case['comparison'])
    gaps, within = {}, True
    for k in ('story','play','mix','return'):
        gaps[k] = candidate['online'][k]['pair'] - ref['online'][k]['pair']
        within &= candidate['online'][k]['pair'] <= ref['online'][k]['pair']+.03
    for n in ('12260','16384'):
        for group in ('story','play'):
            gaps[group+n] = candidate['probes'][n][group]['pair'] - ref['probes'][n][group]['pair']
            within &= candidate['probes'][n][group]['pair'] <= ref['probes'][n][group]['pair']+.03
    checks.update(twice=within,
                  storage=max(candidate['cost'][k]/ref['cost'][k]
                              for k in ('served_bytes','workspace_bytes','weights')) <= .85,
                  same_alarm=candidate['trigger']==ref['trigger'],
                  targets=candidate['cost']['targets']==ref['cost']['targets'])
    checks['passed'] = all(checks.values())
    return dict(tests=checks, gaps=gaps, worst=max(gaps.values()), changed=int((original!=writes).sum()))


def verify(prior, out):
    data = inputs(prior)
    cases, versions = {}, set()
    for seed in SEEDS:
        case, original = controls(prior,seed,data)
        case['full_gates'] = case['gates']
        case['gates'] = {}
        for arm in ARMS:
            values, writes = audit(prior,out,seed,arm,data,versions)
            case['arms'][arm] = values
            case['gates'][arm] = decide(case,values,writes,original)
            print(seed,arm,'verified inheritance, clocks, samples, costs and gates',case['gates'][arm],flush=True)
        cases[seed+'/Gradual'] = case
    assert len(versions)==1
    passing = [arm for arm in ARMS if all(c['gates'][arm]['tests']['passed'] for c in cases.values())]
    summary = read(out/'summary.json')
    teach.progress.exact_fields(summary,dict(cases=cases,passing=passing),'F134')
    assert (out/'comparison.html').read_text().count('const src='+json.dumps(summary,allow_nan=False)) == 1
    print('All controls, trajectories, scores and viewer verified. Passing',passing)


def compare(left, right):
    assert left.resolve()!=right.resolve()
    for seed in SEEDS:
        for arm in ARMS:
            a,b = (root/seed/arm for root in (left,right))
            assert {x.name for x in a.iterdir()} == {x.name for x in b.iterdir()}
            assert (a/'state.json').read_bytes() == (b/'state.json').read_bytes()
            past.same_archive(a/'trace.npz',b/'trace.npz',('online','updates'))
            for n in TIMES:
                file = f'test_{n:05}.npy'
                identical(np.load(a/file),np.load(b/file),file)
            # Both audits already matched their split and step checkpoints to state.json.
            for d in (a,b):
                stamps = read(d/'state.json')['fingerprints']
                for n in TIMES:
                    state = load(d/f'{n:05}.pt')
                    assert (fingerprint(state) if len(state)==1 else smaller.snapshot(state,arm)[0]) == stamps[str(n)]
                assert smaller.snapshot(load(d/'split.pt'),arm)[0] == stamps['split']
            # Check both original private snapshots directly, including every Adam tensor.
            x,y = (load(d/'partial.pt') for d in (a,b))
            assert x['step'] == y['step']
            for key in smaller.names(arm):
                identical(x['weights'][key].numpy(),y['weights'][key].numpy(),key)
                for field in x['moments'][key]:
                    identical(x['moments'][key][field].numpy(),y['moments'][key][field].numpy(),field)
    for file in ('summary.json','comparison.html'):
        assert (left/file).read_bytes() == (right/file).read_bytes()
    print('Exact repeat of all four trajectories, backups, logical states, scores and viewer.')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    torch.set_num_threads(1)
    if sys.argv[1] == '--compare':
        compare(*map(Path,sys.argv[2:]))
    else:
        verify(*map(Path,sys.argv[1:]))
