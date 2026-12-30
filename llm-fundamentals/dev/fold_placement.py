"""F227. Hold Fold attention fixed and move paired names 6,144 bytes later."""
from collections import defaultdict
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

import audit227
from crossed_graph import digest, write
import fold_front as front
import prompt_shift as shift

names, frozen, fold = front.names, front.frozen, front.old
SPEC = frozen.HERE.parent/'tasks/00215-fold-placement.json'
EARLY = '31bab9d2d723814967884abf3a1912a54a068260ea8438914f58cdc2521bff23'
LATE = '7c8748dcbff122e5232fbbd8c692a8eb63fc3132e7e28d7360bf9ac55ccb6c48'
ARMS = ('Dense', 'Fold64', 'Front64', 'Fold128')
ROTATE = ARMS[2:]+ARMS[:2]
ORDERS = (ARMS, ARMS[::-1], ROTATE, ROTATE[::-1])


def bind(cache, archive, prior, recall, probe, votes, transfer, retry, old, late, early):
    """Rebuild the native fixtures by the same paths as the two source studies."""
    assert frozen.load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    with shift.capacity(2048):
        a, _, _, cases, _, report = front.bind(cache, archive, prior, recall, probe,
                                               votes, transfer, retry, old)
    b, _, _, source, shifted, checks = shift.bind(cache, archive, prior, recall, retry)
    assert cases[0] == source[0] and torch.equal(cases[1], source[1])
    assert shifted[1].shape == (256, 2, 2, 8192) and len(checks) == 1024 and not any(checks)
    setup1, study1 = fold.historical(early, EARLY)
    setup2, study2 = fold.historical(late, LATE)
    assert all(setup1[k] == v for k,v in a.items())
    assert all(setup2[k] == v for k,v in b.items())
    front.require(setup1['observations'])
    assert shift.admitted(frozen.load(shift.SPEC), setup2['observations'])
    assert a['gpu'] == b['gpu'] == 'NVIDIA GeForce RTX 4090'
    assert a['weights'] == b['weights'] and a['report'] == b['report']
    code = {**a['code'], **b['code'], **frozen.sources('fold_placement', 'audit227')}
    meta = dict(spec_sha256=digest(SPEC), early=EARLY, late=LATE, code=code,
                gpu=a['gpu'], torch=a['torch'], weights=a['weights'], report=a['report'],
                stream=b['stream'], groups=b['groups'], cases=len(checks))
    return meta, cases, shifted, report, study1['records'], study2['results']


def tie_errors():
    example = np.array([[[1.,1.],[0.,1.]], [[1.,0.],[1.,1.]]])
    return front.src.pairs(example).tolist()


def compare(samples, scores, ref):
    expected = np.array(ref['scores'])
    assert scores.shape == expected.shape == (256, 2, 2)
    samples['outcomes'].extend(front.src.pairs(scores) != front.src.pairs(expected))
    samples['scores'].extend(np.abs(scores-expected).ravel())


def preflight(archive, cases, shifted, report, early, late):
    samples = defaultdict(list)
    samples['ties'] = tie_errors()
    for arm in ARMS[1:]:
        for w in (1,4):
            front.check_layout(shift.T,w,arm)
            samples['layout'].append(0)
    assert fold.work(shift.T,'Fold64') == fold.work(shift.T,'Front64')
    fold.geometry.cache_clear()
    rows, ids, chosen = shift.pilots(*shifted)
    assert {r['group'] for r in rows} == {2,3}
    tokens = ids.flatten(0,2).long().cuda()
    cutoff = torch.tensor([r['target'] for r in rows],device='cuda').repeat_interleave(4)
    positions = torch.arange(shift.T,device='cuda')[None,:]
    edited = torch.where(positions >= cutoff[:,None], (tokens+167)%256, tokens)
    batch = torch.arange(len(tokens),device='cuda')
    for s in shift.SEEDS:
        m = frozen.frozen(archive,int(s))
        for arm in ARMS:
            fold.install(m,arm)
            with shift.capacity(2048):
                compare(samples,names.probe.score(m,*cases),early[s][arm])
            if arm == 'Dense':
                raw = names.probe.score(m,*shifted)
                compare(samples,raw,late[s][arm])
                samples['qualified'].extend(int(front.src.pairs(raw[sl]).sum())
                                            for sl in shift.GAPS.values())
            else:
                samples['attention'].extend(fold.late_checks(m,arm,report))
            diff = (m(tokens)-m(edited)).abs()
            samples['future'].append(max(float(x[:i].max()) for x,i in zip(diff,cutoff.tolist())))
            samples['visible'].append(float(diff[batch,cutoff].amax(1).min()))
            actual = names.probe.score(m,rows,ids)
            expected = names.audit.log_scores(m,rows,ids.numpy(),False,'cuda')
            samples['pilot'].append(float(np.max(abs(actual-expected))))
        print(s,'reproduced early readers and shifted Dense',samples['qualified'][-2:],flush=True)
        del m
    obs = shift.observations(frozen.load(SPEC),samples)
    print(obs,flush=True)
    assert shift.admitted(frozen.load(SPEC),obs)
    return dict(observations=obs,pilots=chosen)


def decide(results):
    passed = {arm:{} for arm in ARMS[1:]}
    for gap in shift.GAPS:
        for s in shift.SEEDS:
            assert results[s]['Dense'][gap]['both'] >= 80
        for arm in passed:
            passed[arm][gap] = all(5*results[s][arm][gap]['both'] >=
                                    4*results[s]['Dense'][gap]['both'] for s in shift.SEEDS)
    return dict(decision='success' if all(passed['Fold128'].values()) else 'negative',
                passed=passed)


def measure(m, arm, shifted):
    """Full native score path with wall time recorded separately from prefill."""
    fold.install(m,arm)
    # Dense here tells F217 to call m as installed, without any request wrapper.
    return shift.timed(m,'Dense',*shifted)


@torch.inference_mode()
def main(mode, out, cache, archive, *sources):
    if not __debug__:
        raise RuntimeError('Keep verification enabled')
    out.mkdir(exist_ok=True,parents=True)
    meta,cases,shifted,report,early,late = bind(cache,archive,*sources)
    setup = out/'setup.json'
    with front.readers(), patch.object(fold,'ORDERS',ORDERS):
        if mode == 'preflight':
            obs = preflight(archive,cases,shifted,report,early,late)
            write(setup,dict(**meta,**obs))
            return
        assert mode in ('run','verify')
        check = frozen.load(setup)
        assert all(check[k] == v for k,v in meta.items())
        assert shift.admitted(frozen.load(SPEC),check['observations'])
        replay = mode == 'verify'
        saved = frozen.load(out/'scores.json') if replay else None
        rows, tokens = shifted
        draws = np.random.default_rng(227).integers(0,128,(5000,128))
        results, timings = {}, {}
        for s in shift.SEEDS:
            m = frozen.frozen(archive,int(s))
            records = results[s] = {}
            for arm in ARMS:
                if replay:
                    fold.install(m,arm)
                    repeated = names.audit.log_scores(m,rows,tokens.numpy(),False,'cuda')
                    previous = saved['results'][s][arm]
                    raw = np.array(previous['scores'])
                    np.testing.assert_allclose(raw,repeated,atol=1e-6,rtol=0)
                    timing = previous['timing']
                else:
                    raw,timing = measure(m,arm,shifted)
                if arm == 'Dense':
                    np.testing.assert_allclose(raw,late[s]['Dense']['scores'],atol=1e-6,rtol=0)
                v = records[arm] = shift.record(rows,raw,timing,early[s][arm],draws)
                for gap,sl in shift.GAPS.items():
                    base = np.asarray(records['Dense']['scores'])[sl]
                    v[gap]['versus_dense'] = shift.paired(raw[sl],base,draws)
                print(s,arm,v['medium']['both'],v['far']['both'],
                      round(v['far']['correct_bits'],4),flush=True)
            fold.geometry.cache_clear()
            if replay:
                clock = saved['timings'][s]
                assert fold.speed(clock['trials']) == clock['summary']
            else:
                clock = fold.benchmark(m,report)
            timings[s] = clock
            del m
        costs = {arm:fold.work(8192,arm) for arm in ARMS[1:]}
    data = dict(setup=digest(setup), results=results, timings=timings,
                costs=costs, summary=decide(results))
    if replay:
        assert data == saved
        audit = audit227.check(out,*sources[-2:])
        write(out/'audit.json',audit)
    write(out/('verified.json' if replay else 'scores.json'),data)
    print(mode,data['summary'],flush=True)


if __name__=='__main__':
    with shift.capacity(8192):
        main(sys.argv[1],*map(Path,sys.argv[2:]))
