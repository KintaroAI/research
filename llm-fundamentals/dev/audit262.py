"""F262. CPU recount of the three discrete writers under F259's matched schedule."""
from hashlib import sha256
import math
from pathlib import Path
import sys

import numpy as np

from audit257 import digest, load
import audit259


HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00250-subword-bits.json'
ARMS = ('Direct', 'Spread', 'Bits')


def qualifies(item):
    """Use the underlying recovery rates, independently of report flags."""
    clean = item['clean']['acc']
    return (clean-item['shuffle']['acc'] >= .10-1e-12 and
            all(clean-item[slot]['acc'] >= .02-1e-12 for slot in ('first', 'second')) and
            item['top'] <= .05)


def decision(arms):
    assert set(arms) == set(ARMS)
    return 'success' if any(qualifies(item) for item in arms.values()) else 'negative'


def _schedule(out, name, record, order):
    """Rebuild the F259 order and decay. Spread alone uses an auxiliary loss."""
    for key, suffix in [('log','-updates.npz'), ('weights','.pt'), ('raw','.npz')]:
        assert record[key] == digest(out/(name+suffix))
    steps = record['steps']
    assert steps in (5000, 10000) and 0 < record['seconds'] <= 1800
    history = record['history']
    assert set(history) == {'0', '500', '2000', '5000', str(steps)}
    for h in history.values():
        assert 1 <= h['pairs'] <= 2048 and 0 < h['top'] <= 1
        assert 0 <= h['acc'] <= 1 and 0 <= h['shuffle'] <= 1
    stop = all(h['top'] > .95 and h['acc']-h['shuffle'] < .01
               for h in (history['2000'], history['5000']))
    assert stop == (steps == 5000)
    with np.load(out/(name+'-updates.npz')) as data:
        starts, rates, log = data['starts'], data['rates'], data['log']
    np.testing.assert_array_equal(starts, order[:steps])
    def rate(i):
        if i <= 400:
            return .0005*i/400
        return .00005+.000225*(1+math.cos(math.pi*(i-400)/9600))
    np.testing.assert_array_equal(rates, np.array([rate(i) for i in range(1,steps+1)], dtype='f4'))
    assert log.shape == (steps, 4) and np.isfinite(log).all() and log.min() >= 0
    np.testing.assert_allclose(log[:,0], log[:,2]+log[:,3], rtol=1e-6, atol=1e-7)
    if name == 'Spread':
        assert log[:,3].max() > 0 and log[:,3].max() <= .1*math.log(4096)+1e-5
    else:
        assert not log[:,3].any()


def _prior(setup, f257, f259):
    assert setup['f257'] == digest(f257/'verified.json')
    source = load(f257/'verified.json')
    assert source == load(f257/'scores.json') and source['decision'] == 'success'
    assert source['setup'] == digest(f257/'setup.json')
    for split, entry in source['splits'].items():
        assert entry['sha'] == digest(f257/(split+'.bin'))
        assert (f257/(split+'.bin')).stat().st_size == 2*entry['tokens']
    assert setup['f259'] == digest(f259/'verified.json')
    prior = load(f259/'verified.json')
    assert prior == load(f259/'scores.json') and prior['setup'] == digest(f259/'setup.json')
    old = load(f259/'setup.json')
    assert old['f257'] == setup['f257']
    assert setup['signatures']['Direct'] == old['signatures']['Hard']
    for name, expected in old['code'].items():
        assert expected == digest(HERE/(name+'.py'))
    hard = prior['arms']['Hard']
    assert hard['pairs'] == 1 and hard['top'] == 1 and hard['n'] == 16384
    info = prior['updates']['Hard']
    assert info['steps'] == 5000
    audit259._schedule(f259, 'Hard', info, source['splits']['train']['tokens'])
    with np.load(f259/'Hard.npz') as raw:
        wire = raw['wire']
        assert wire.shape == (16384, 3) and (wire == wire[0]).all()
    return source['splits']['train']['tokens'], info['history']['5000']


def _arm(out, name, ids):
    with np.load(out/(name+'.npz')) as raw:
        np.testing.assert_array_equal(ids, raw['ids'])
        pred, loss = raw['pred'], raw['loss']
        vectors, wire, codes = raw['vectors'], raw['wire'], raw['codes']
    assert wire.shape == (len(ids), 3) and codes.shape == (len(ids), 2)
    audit259._serialization(wire, vectors, codes)
    item = audit259.measure(ids, pred, loss, wire, vectors, codes)
    audit259._recount(ids, pred, wire, item)
    audit259._messages(wire, pred, item)
    assert (loss[pred != ids] >= .99995).all()
    for j, key in enumerate(audit259.CONDITIONS):
        bits = math.fsum(loss[j].ravel())/ids.size
        assert abs(bits-item[key]['bits']) < 1e-10
    # Reapply all three thresholds in integer counts on this fixed panel.
    hits = [np.count_nonzero(y == ids) for y in pred]
    _, counts = np.unique(wire, axis=0, return_counts=True)
    ok = (10*(hits[0]-hits[1]) >= ids.size and
          50*min(hits[0]-hits[2], hits[0]-hits[3]) >= ids.size and
          20*int(counts.max()) <= len(ids))
    assert qualifies(item) == ok
    return item


def audit(out, f257, f259):
    record = load(out/'verified.json')
    assert record == load(out/'scores.json') and record['setup'] == digest(out/'setup.json')
    setup = load(out/'setup.json')
    assert setup['spec_sha256'] == digest(SPEC)
    spec = load(SPEC)
    assert spec['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    assert '3090' in setup['device'] and set(setup['signatures']) == set(ARMS)
    signatures = setup['signatures']
    assert signatures['Direct'] == signatures['Spread'] != signatures['Bits']
    gates = spec['input']+spec['control']+spec['measurement']
    for rule, actual in zip(gates, setup['observations'], strict=True):
        assert rule['group'] == actual['group'] and rule['metric'] == actual['metric']
        assert actual['count'] >= rule['min_count']
        assert rule['op'] == '==' and actual['value'] == rule['limit']
    assert {'audit262', 'subword_bits'} <= set(setup['code'])
    for name, value in setup['code'].items():
        assert value == digest(HERE/(name+'.py'))
    length, hard = _prior(setup, f257, f259)
    order = np.random.default_rng(2591).integers(0, length-7, size=(10000, 256))
    assert sha256(order).hexdigest() == setup['starts']
    text = np.fromfile(f257/'report.bin', dtype='<u2')
    ids = text[np.arange(16384)[:, None]*120+np.arange(8)]
    assert set(record['arms']) == set(record['updates']) == set(ARMS)
    agreement = load(out/'agreement.json')
    assert set(agreement) == set(ARMS) and all(0 <= diff <= 1e-5 for diff in agreement.values())
    arms = {}
    print('Hard 5k validation', hard)
    for name in ARMS:
        info = record['updates'][name]
        _schedule(out, name, info, order)
        item = _arm(out, name, ids)
        assert item == record['arms'][name], name
        arms[name] = item
        print(name, '5k validation', info['history']['5000'], 'qualifies', qualifies(item))
    assert decision(arms) == record['decision']
    print('F262 CPU recount passed', decision(arms))


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 4
    audit(*map(Path, sys.argv[1:]))
