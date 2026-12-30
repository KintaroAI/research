"""F442. Three more stages of current text, six immutable message dates, four practice policies."""
from pathlib import Path
import sys

import numpy as np
import torch

from subword_common import HERE, digest, load, fingerprint, observations, write
from subword_countwords import store
import lifespan_data as data
import lifespan_score as score
import lifespan_train as practice

SPEC = HERE.parent/'tasks/00430-subword-lifespan.json'
CODE = ('subword_lifespan', 'lifespan_data', 'lifespan_train', 'lifespan_score', 'test_subword_lifespan',
        'audit442', 'lifespan_view', 'subword_slots')
eq = np.testing.assert_array_equal


def load_data(root, check):
    paths, original, reports, weights = data.pinned(root)
    assert load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    probes = data.archives(paths, original, reports)
    train = data.stream(paths[257], 'train')
    vocab = [bytes.fromhex(x) for x in load(paths[257]/'pieces.json')]
    offsets = data.ancestors(train, vocab, original, reports)
    batches, records, meta = data.data(train, vocab, offsets, check)
    code = original[411]['code'].copy()
    code.update({k: digest(HERE/(k+'.py')) for k in CODE})
    meta.update(code=code, spec_sha256=digest(SPEC), numpy=np.__version__, torch=str(torch.__version__),
                sources={str(k): sha for k, (_, sha) in data.SOURCES.items()},
                inputs={k: fingerprint(v) for k, v in probes.items() if k != 'prior'},
                history={k: fingerprint(v) for k, v in probes['prior'].items()},
                weights={str(g): digest(p) for g, p in weights.items()})
    for arm in score.ARMS:
        for g in range(3, 6):
            pair = score.slots(arm, g)
            assert pair.shape == (60, 2) and pair.max() < g
            records[arm+'G'+str(g)] = pair
    return meta, probes, weights, batches, records


def initial(m, inputs, archive, check):
    local = practice.evaluate(m, inputs, archive, initial=True)
    rows, current = score.hits(local, inputs['ids'], inputs['perm'])
    reference = {}
    for i, name in enumerate(data.PREVIOUS):
        reference['G'+str(i)] = np.equal(inputs['prior'][name], inputs['ids']).all(1)
    for level in score.LEVELS:
        reference[level] = score.order.score(inputs['prior'][level+'Contiguous'], inputs['perm'])[1]
    proof = {}
    for k, old in reference.items():
        live = current[k]
        if k in score.LEVELS:
            damaged = score.order.score(np.roll(local[k], 1, axis=0), inputs['perm'])[1]
            floor, limit = score.FLOORS[k], .10
        else:
            i = int(k[-1])
            shifted = np.roll(local['decoded'][i], 1024, axis=0)
            if check:
                alt = practice.base.reader.receive(m.tree, np.roll(archive[i], 1024, axis=0), 16, 3)[1]
                eq(shifted, alt)
            damaged = np.equal(shifted, inputs['ids']).all(1)
            floor, limit = .85, .05
        assert abs(old.mean()-live.mean()) <= .01 and (old == live).mean() >= .98
        assert live.mean() >= floor and damaged.mean() < limit
        proof[k] = dict(previous=int(old.sum()), exact=rows[k]['exact'],
                        same=int((old == live).sum()), damaged=int(damaged.sum()), count=len(old))
    return local, proof


def reference_check():
    def item(mean, low):
        return dict(mean=mean, bounds=[low, 1.])
    assert score.status(True, .85, .45, .4, [item(-.049, -.049)]) == 'success'
    assert score.status(True, .85, .45, .4, [item(-.05, -.05)]) == 'inconclusive'
    assert score.status(True, .85, .45, .4, [item(-.051, -.06)]) == 'negative'
    assert score.primary('success', True, [item(-.02, -.02)]) == 'success'
    assert score.primary('success', True, [item(-.02, -.021)]) == 'inconclusive'
    assert score.primary('success', True, [item(-.021, -.021)]) == 'negative'
    assert score.primary('success', False, []) == 'unresolved'
    paired = np.arange(10, dtype='f8')
    result = score.bootstrap({'a': paired, 'b': -paired}, 4423)
    np.testing.assert_allclose(result['a']['bounds'], -np.array(result['b']['bounds'])[::-1])


def preflight(out, cfg, weights, batches):
    reference_check()
    x = practice.base.gpu(batches[0, :3].astype('i8'))
    cfg['practice'] = practice.qualify(weights, x)
    gates = dict(schedule=3*data.WINDOWS, setup=3, repeat=5, practice=4,
                 rotation=2, balance=12, decision=6)
    cfg['observations'] = observations(SPEC, {k: (0, v) for k, v in gates.items()})
    write(out/'setup.json', cfg)
    print('G2 reference', cfg['reference'])
    print('Graph rotation', cfg['practice']['Rotate'])


def storage(arm, g, sizes):
    used = sorted(set(score.slots(arm, g).ravel().tolist()))
    needed = [sizes[i] for i in used]
    return dict(writers=used, disk=sum(x['bytes'] for x in needed),
                tensor=sum(x['tensor'] for x in needed),
                active_tensor=2*sizes[0]['tensor'])


def run(out, weights, inputs, batches, prepared, previous, zero, replay):
    start = load(out/'scores.json') if replay else None
    files = {}
    for label, arrays in [('Stream', prepared), ('Start', zero)]:
        files[label] = store(out, label, arrays, replay)[0]
    snapshots, initial_paths, early = {}, {}, {}
    for i, path in weights.items():
        name = 'G'+str(i)
        initial_paths[i] = out/(name+'.tree.pt')
        early[i] = snapshots[name] = practice.snapshot(path, initial_paths[i], replay)
    trained, readings = {}, {'Start': zero}
    rate = practice.base.gpu(prepared['rate'])
    for arm in score.ARMS:
        sources, sizes = initial_paths.copy(), early.copy()
        old = previous.copy()
        m = practice.student(weights[2])
        for g in range(3, 6):
            label = arm+'G'+str(g)
            resuming = start['training'][label] if replay else None
            x = practice.base.gpu(batches[g-3].astype('i8')) if not replay else None
            info = practice.train(arm, g, sources, m, x, rate, inputs['val'], out, resuming)
            del x
            policy = prepared[label]
            for j, row in enumerate(info['sources']):
                assert row == [sizes[int(i)]['state'] for i in policy[j]]
            use = storage(arm, g, sizes)
            if replay:
                assert info['storage'] == use
            info['storage'] = use
            trained[label] = info
            sources[g] = out/(label+'.tree.pt')
            sizes[g] = snapshots[label] = practice.snapshot(out/(label+'.pt'), sources[g], replay)
            a = readings[label] = practice.evaluate(m, inputs, old)
            files[label] = store(out, label, a, replay)[0]
            old.append(a['wire'])
            status, _ = score.hits(a, inputs['ids'], inputs['perm'])
            print(label, {k: v['exact'] for k, v in status.items()}, flush=True)
            if not replay:
                write(out/(label+'.json'), dict(training=info, raw=files[label], snapshot=sizes[g],
                                                 counts=status))
            if info['steps'] < data.STEPS:
                break
        del m
    report = score.score(readings, inputs['ids'], inputs['perm'], trained)
    report.update(setup=digest(out/'setup.json'), training=trained, raw=files, snapshots=snapshots)
    if replay:
        assert report == start
    write(out/('verified.json' if replay else 'scores.json'), report)
    print(report['decision'], report['paths'])


def main(mode, out, root):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.60)
    out.mkdir(exist_ok=True, parents=True)
    check = mode == 'preflight'
    cfg, inputs, weights, batches, prepared = load_data(root, check)
    cfg['device'] = torch.cuda.get_device_name()
    assert '4090' in cfg['device']
    m = practice.student(weights[2])
    state = cfg['initial'] = practice.base.state(m)
    cfg['parameters'] = {label: sum(p.numel() for p in module.parameters())
                         for label, module in [('live', m), ('tree', m.tree)]}
    early = [inputs['prior'][k] for k in ('oldwire', 'middlewire', 'wire')]
    zero, cfg['reference'] = initial(m, inputs, early, check)
    assert practice.base.state(m) == state
    del m
    if check:
        preflight(out, cfg, weights, batches)
        return
    proof = load(out/'setup.json')
    assert all(row['value'] == 0 for row in proof.pop('observations'))
    assert proof.pop('practice') and proof == cfg
    run(out, weights, inputs, batches, prepared, early, zero, mode == 'verify')
    for k, v in inputs['prior'].items():
        assert fingerprint(v) == cfg['history'][k]


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
