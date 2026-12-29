"""F161. F157's actual normalized training path, retaining all Tree channels."""
from contextlib import contextmanager
from datetime import datetime
import math
from pathlib import Path
import signal
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

import normalized_stories as training
from crossed_graph import digest, write
from story_corpus import fingerprint

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00149-tree-long.json'
SEEDS = (1461, 1462)
base, long, audit = training.base, training.long, training.audit
read = training.read


@contextmanager
def native():
    """Same binding order as F157. Only the new trainer's plan pointer changes."""
    with training.enable(157), long.native(), patch.object(base, 'SPEC', SPEC):
        assert base.Reader is audit.Reader is training.Reader
        assert (base.B, base.T, base.STEPS) == (2, 8192, 100000)
        assert long.smaller.schedule is training.rate.lower and base.prefix_test is long.prefix
        yield


def check_reader(model):
    assert type(model) is training.Reader and model.kind == 'tree' and model.arm == 'Tree'
    assert model.width == 256 and model.order is None and model.inv is None
    assert {k: tuple(v.shape) for k, v in model.named_parameters()} == audit.f143.shapes('Dense')
    assert all(len(layer.qkv._forward_hooks) == 1 for layer in model.layers)
    assert all(p.dtype == torch.float32 for p in model.parameters())


def upstream(short, previous):
    info = training.qualified(157, previous)
    earlier = training.qualified(156, short)
    assert info['shape'] == [2, 8192]
    assert all(info[k] == v for k, v in long.identities().items())
    assert earlier['torch'] == info['torch'] == torch.__version__
    assert '4090' in earlier['gpu'] and '3090' in info['gpu']
    assert info['source'] == earlier['source'] == base.sources()
    assert info['schedule'] == info['rate_sha'] == earlier['rate_sha'] == training.independent_schedule()
    for k in ('train', 'validation', 'report', 'shards', 'code'):
        assert earlier['corpus'][k] == info['corpus'][k]
    assert info['fits']['Tree']['initial'] == info['fits']['Dense']['initial'] == earlier['fits']['Tree']['initial']
    row = read(previous/'Dense-1461.json')
    audit.check_record(row, 'Dense', 1461, info['draws']['1461'], info['corpus']['bigram'])
    assert training.rate.stable(row) and row['source'] == info['source']
    return info


def identities(short, previous):
    spec = read(SPEC)
    assert spec['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    files = ('tree_long', 'check_tree_long', 'verify_crossed')
    return dict(spec_sha256=digest(SPEC), source=base.sources(), normalization='F151',
                schedule=training.independent_schedule(), files={k: digest(HERE/(k+'.py')) for k in files},
                short=digest(short/'setup.json'), previous=digest(previous/'setup.json'),
                dense=digest(previous/'Dense-1461.json'), shape=[2, 8192], torch=torch.__version__)


def schedule():
    rates = base.rates()
    assert rates.shape == (100000,) and rates.dtype == torch.float32
    assert fingerprint(rates.cpu().numpy()) == training.independent_schedule()
    return training.rate.check_schedule()


def graph_check(cache):
    train = base.rows(cache, 'train')
    indices, _ = base.draws(1461)
    return base.qualify('Tree', train, indices)


def controls(cache):
    batch = base.rows(cache, 'validation')[:2, :-1].long()
    result = training.cpu_test('Tree', batch[0].cpu())
    # F156's GPU probe originally enabled pooled-key checks for Cross alone.
    bound = training.high.bound
    with patch.object(training.high, 'bound', lambda z, _: bound(z, True)):
        result['layers'] = training.gpu_test('Tree', batch)
    return result


def observations(info, previous):
    n = 8388608
    graph, check = info['graph'], info['controls']
    assert len(check['layers']) == 4 and len(graph['future']) == 5
    assert np.asarray(graph['losses']).shape == (8, 2) and np.isfinite(graph['losses']).all()
    obs = []
    def add(metric, group, value, count):
        obs.append(dict(metric=metric, group=group, value=value, count=count))

    add('errors', 'native rows', info['row_errors'], 201088)
    add('mismatch', 'permutations', sum(info['draws'][s] != previous['draws'][s] for s in ('1461', '1462')), 2)
    add('mismatch', 'initialization',
        sum(graph['initial'] != previous['fits'][a]['initial'] for a in ('Dense', 'Tree')), 2)
    add('errors', 'rate', info['rate_errors'], 100000)
    good, bad, uniform = info['scorer']
    add('accuracy', 'oracle', good/n, n)
    add('accuracy', 'rotated', bad/n, n)
    add('bits', 'bigram', info['corpus']['bigram'], n)
    add('ineffective', 'plain', int(check['change'] <= .001), 1)
    add('error', 'eight bits', uniform, n)
    add('error', 'prefix', max(graph['future']), 5)
    add('error', 'direct', check['reference'], 1)
    add('error', 'cache', check['cache'], 385)
    add('errors', 'projection', sum(x['errors']+x['values'] for x in check['layers']), 4)
    add('bound', 'attention', max(x['bound'] for x in check['layers']), 4)
    add('errors', 'updates', graph['errors'], 8)
    add('relative', 'displacement', graph['relative'], 1)
    return obs


def qualified(out, short, previous):
    info = read(out/'setup.json')
    old = upstream(short, previous)
    assert all(info[k] == v for k, v in identities(short, previous).items())
    assert info['gpu'] == torch.cuda.get_device_name() and '4090' in info['gpu']
    assert info['uuid'] == str(torch.cuda.get_device_properties(0).uuid)
    assert info['corpus'] == old['corpus']
    assert info['observations'] == observations(info, old)
    spec = read(SPEC)
    rules = spec['input'] + spec['control'] + spec['measurement']
    measures = {(i['metric'], i['group']): i for i in info['observations']}
    assert len(rules) == len(measures) == len(info['observations'])
    for rule in rules:
        item = measures[rule['metric'], rule['group']]
        a, b = item['value'], rule['limit']
        assert math.isfinite(a) and item['count'] >= rule['min_count']
        assert {'==': a == b, '<=': a <= b, '<': a < b}[rule['op']], item
    return info


def setup(out, cache, short, previous):
    assert not (out/'setup.json').exists()
    assert '4090' in torch.cuda.get_device_name() and torch.cuda.device_count() == 1
    old = upstream(short, previous)
    info = identities(short, previous)
    check_reader(base.reader('Tree', 1461))
    data = base.check(cache)
    assert data == old['corpus'] and not data['overlaps'] and not data['shift_errors']
    draws = {}
    for seed in SEEDS:
        idx, sha = base.draws(seed)
        assert idx.shape == (100000, 2) and torch.all(idx.flatten().bincount() == 1)
        draws[str(seed)] = sha
    info.update(corpus=data, draws=draws, gpu=torch.cuda.get_device_name(),
                uuid=str(torch.cuda.get_device_properties(0).uuid), rate_errors=schedule(),
                row_errors=long.count_errors(cache), scorer=base.check_scorer(base.rows(cache, 'report')))
    print('Data and scorer checked', info['scorer'])
    info['graph'] = graph_check(cache)
    info['controls'] = controls(cache)
    info['observations'] = observations(info, old)
    write(out/'setup.json', info)
    print(info['observations'])
    qualified(out, short, previous)


def estimate(cost):
    evidence = read(cost/'verified.json')
    assert evidence['setup'] == digest(cost/'setup.json') and evidence['timing'] == digest(cost/'timing.json')
    assert evidence['verifier'] == digest(HERE/'check_normalized_cost.py')
    assert '4090' in evidence['device']['name']
    ms = evidence['shapes']['2x8192']['arms']['Tree']['ms']
    assert 0 < ms < math.inf
    return ms*100.  # 100,000 updates, milliseconds to seconds.


def required(predicted, first_wall=0.):
    return 1.10*max(predicted, first_wall)


def train(out, cache, short, previous, cost, seed, until):
    assert seed in SEEDS
    info = qualified(out, short, previous)
    assert not schedule()
    label = f'Tree-{seed}'
    budget = out/(label+'-budget.json')
    assert not (out/(label+'.json')).exists()
    predicted = estimate(cost)
    first_wall = 0.
    if seed == 1462:
        first = read(out/'Tree-1461.json')
        assert first['final']['step'] == 100000 and training.rate.stable(first), 'unstable first fit'
        first_wall = read(out/'Tree-1461-budget.json')['wall']
        assert first_wall >= first['final']['seconds']
    cutoff = datetime.fromisoformat(until)
    assert cutoff.tzinfo is not None
    now = time.time()
    remaining = cutoff.timestamp()-now
    reserve = required(predicted, first_wall)
    print(label, 'buffered seconds', reserve, 'available', remaining)
    if reserve > remaining:
        raise RuntimeError('insufficient time for the full buffered fit, skip '+label)
    ledger = dict(setup=digest(out/'setup.json'), cost=digest(cost/'verified.json'), seed=seed,
                  predicted=predicted, previous_wall=first_wall, required=reserve,
                  launch=now, cutoff=cutoff.timestamp())
    if budget.exists():
        old = read(budget)
        assert all(old[k] == ledger[k] for k in ('setup', 'cost', 'seed'))
    write(budget, ledger)
    def timeout(*_):
        raise TimeoutError('F161 fit deadline reached')
    signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, max(.001, cutoff.timestamp()-time.time()))
    try:
        # Identical AdamW, gradient clipping, graph capture, data and evaluation to F157.
        base.train(out, cache, [label])
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    record = read(out/(label+'.json'))
    assert record['draw_sha'] == info['draws'][str(seed)] and record['final']['step'] == 100000
    ledger.update(wall=time.time()-now, stable=training.rate.stable(record),
                  record=digest(out/(label+'.json')), checkpoint=digest(out/(label+'-final.pt')))
    write(budget, ledger)
    print('Completed', label, ledger)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('F161 requires assertions enabled')
    paths = tuple(map(Path, sys.argv[2:6]))
    paths[0].mkdir(parents=True, exist_ok=True)
    with native():
        if sys.argv[1] == 'setup':
            setup(*paths)
        elif sys.argv[1] == 'train':
            train(*paths, Path(sys.argv[6]), int(sys.argv[7]), sys.argv[8])
        else:
            raise ValueError(sys.argv[1])
