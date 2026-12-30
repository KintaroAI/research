"""F258. CPU-only recount from the saved schedule, text predictions and spelling scores."""
import math
import operator
from pathlib import Path
from statistics import median
import sys

import numpy as np

from audit257 import load, digest

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00246-subword-dense.json'


def check_setup(folder, f257):
    saved = load(folder/'setup.json')
    task = load(SPEC)
    assert saved['spec_sha256'] == digest(SPEC)
    assert digest(SPEC.with_suffix('.md')) == task['plan_sha256']
    assert '4090' in saved['device']
    for name, sha in saved['code'].items():
        assert digest(HERE/(name+'.py')) == sha
    assert saved['f257'] == digest(f257/'verified.json')
    prior = load(f257/'verified.json')
    assert prior['decision'] == 'success' and prior == load(f257/'scores.json')
    assert prior['setup'] == digest(f257/'setup.json')
    for name, sha in load(f257/'setup.json')['artifacts'].items():
        assert sha == digest(f257/name)
    assert set(prior['splits']) == {'train','report','validation'}
    for part, item in prior['splits'].items():
        path = f257/(part+'.bin')
        assert path.stat().st_size == 2*item['tokens'] and item['sha'] == digest(path)
    predicates = {'==':operator.eq, '<=':operator.le, '>=':operator.ge}
    rules = task['input']+task['control']+task['measurement']
    for rule, fact in zip(rules, saved['observations'], strict=True):
        assert (fact['group'],fact['metric']) == (rule['group'],rule['metric'])
        assert fact['count'] >= rule['min_count'] and math.isfinite(fact['value'])
        assert predicates[rule['op']](fact['value'], rule['limit'])
    return prior['splits']['train']


def schedule(folder, record, count):
    assert record['setup'] == digest(folder/'setup.json')
    assert record['log'] == digest(folder/'updates.npz')
    assert record['weights'] == digest(folder/'terminal.pt')
    assert 0 < record['seconds'] < 2700
    # Tied table, four attention/MLP blocks with two norms, final norm.
    assert record['parameters'] == 14098*256+4*(12*256**2+9*256)+2*256
    rows = (count-1)//1024
    steps = rows//8
    assert record['steps'] == steps
    expected = np.arange(rows)
    np.random.default_rng(2581).shuffle(expected)
    with np.load(folder/'updates.npz') as data:
        order, rates, log = data['order'], data['rates'], data['log']
    assert order.shape == (steps,8) and np.issubdtype(order.dtype, np.integer)
    np.testing.assert_array_equal(order.ravel(), expected[:steps*8])
    assert len(np.unique(order)) == 8*steps and (order.max()+1)*1024 < count
    assert log.shape == (steps,2) and np.isfinite(log).all() and (log >= 0).all()
    def rate(i):
        if i <= 1000:
            return i*5e-7
        angle = math.pi*(i-1000)/(steps-1000)
        return .00005 + .000225*(1+math.cos(angle))
    want = np.array([rate(i) for i in range(1,steps+1)], dtype=np.float32)
    np.testing.assert_array_equal(rates, want)
    history = record['validation']
    assert set(history) == {'0','500','2000','5000','10000','20000',str(steps)}
    assert all(math.isfinite(x) and x >= 0 for x in history.values())
    assert history['2000'] <= math.log2(10000)


def text(f257, train, costs, pred):
    assert costs.shape == pred.shape == (256,1024)
    assert np.isfinite(costs).all() and costs.min() >= 0
    assert np.issubdtype(pred.dtype, np.integer) and 0 <= pred.min() and pred.max() < 10000
    ids = np.memmap(f257/'train.bin', mode='r', dtype='<u2')
    freq = np.zeros(10000,dtype=np.int64)
    for start in range(0,len(ids),2**20):
        block = ids[start:start+2**20]
        assert block.max() < len(freq)
        freq += np.bincount(block, minlength=len(freq))
    assert freq.tolist() == train['frequencies'] and len(ids) == train['tokens']
    # Exactly one shifted target per position. Exclude the first input, retain row boundaries.
    target = np.fromfile(f257/'report.bin', dtype='<u2', offset=2, count=256*1024)
    assert target.size == costs.size and target.max() < 10000
    histogram = np.bincount(target, minlength=10000)
    pieces = load(f257/'pieces.json')
    assert len(pieces) == 10000
    size = sum(int(n)*len(bytes.fromhex(x)) for n,x in zip(histogram,pieces,strict=True))
    baseline = math.log2(len(ids)+10000)-math.fsum(
        int(n)*math.log2(int(f)+1) for n,f in zip(histogram,freq,strict=True))/target.size
    total = math.fsum(costs.flat)
    return dict(bytes=size, bits=total/target.size, bits_byte=total/size, unigram=baseline,
                accuracy=float(np.count_nonzero(pred.ravel()==target)/target.size))


def stats(values):
    if not values:
        return {'n':0}
    won = lost = 0
    own, other, changes = [], [], []
    for pair in values:
        left, right = pair
        won += int(left[0] > left[1] and right[1] > right[0])
        lost += int(left[0] < left[1] and right[1] < right[0])
        own.extend((-left[0],-right[1]))
        other.extend((-left[1],-right[0]))
        changes.append((left[0]-left[1]-(right[0]-right[1]))/2)
    return dict(n=len(values), both=won, reversed=lost, correct_bits=math.fsum(own)/len(own),
                swapped_bits=math.fsum(other)/len(other), median=median(changes))


def names(rows, scores):
    assert len(rows) == 512 and scores.shape == (512,2,2)
    assert np.isfinite(scores).all() and scores.max() <= 0
    assert len({r['template'] for r in rows}) == len({r['doc'] for r in rows}) == 512
    assert {(r['source'],r['row']) for r in rows} == {
        (source,i) for source in (228,242) for i in range(256)}
    result = {}
    for label, size in [('medium',128),('far',128),('transfer',256)]:
        values, gaps, cues, both, near, far = [], [], [], [], [], []
        for row, pair in zip(rows,scores,strict=True):
            if row['group'] != label:
                continue
            assert row['source'] == (242 if label == 'transfer' else 228)
            assert row['gap'] >= 0 and min(row['crop_bytes'],row['crop_tokens']) >= 0
            assert row['cue'][0][0] == row['cue'][1][0]
            lengths = []
            for j, (start, stop) in enumerate(row['cue']):
                for k in range(2):
                    a,b = row['lo'][j][k],row['end'][j][k]
                    assert 0 < start < stop <= a < b <= 1024
                    assert a-stop == row['token_gap']
                    lengths.append(b-a)
            assert lengths[:2] == lengths[2:]
            if row['cue'][0][1] == row['cue'][1][1]:
                cues.append(pair)
                if len(set(lengths)) == 1:
                    both.append(pair)
            (near if row['gap'] < 1024 else far).append(pair)
            values.append(pair)
            gaps.append(row['token_gap'])
        assert len(values) == size
        group = dict(**stats(values), gap_min=min(gaps), gap_max=max(gaps),
                     gap_median=median(gaps), equal_cue=stats(cues), equal_both=stats(both))
        if label == 'transfer':
            assert (len(near),len(far)) == (189,67)
            group.update(short=stats(near),long=stats(far))
        result[label] = group
    return result


def compare(saved, recount):
    if isinstance(recount,dict):
        assert set(saved) == set(recount)
        for key, value in recount.items():
            compare(saved[key], value)
    elif isinstance(recount,(int,np.integer)):
        assert saved == recount
    else:
        assert math.isclose(saved, recount, rel_tol=1e-12, abs_tol=1e-12), (saved,recount)


def audit(folder,f257):
    train = check_setup(folder,f257)
    prior = load(folder/'verified.json')
    assert prior == load(folder/'scores.json')
    assert prior['rows'] == digest(folder/'rows.json')
    assert prior['raw'] == digest(folder/'predictions.npz')
    agreement = load(folder/'agreement.json')
    assert set(agreement) == {'tokens','spellings'}
    assert all(0 <= x <= 1e-5 for x in agreement.values())
    schedule(folder,prior['training'],train['tokens'])
    with np.load(folder/'predictions.npz') as raw:
        report = text(f257,train,raw['cost'],raw['predictions'])
        groups = names(load(folder/'rows.json'),raw['scores'])
    compare(prior['text'], report)
    compare(prior['names'], groups)
    passed = report['bits'] < report['unigram']
    for group, threshold in [('medium',80), ('far',80), ('transfer',128)]:
        passed &= groups[group]['both'] >= threshold and groups[group]['median'] > 0
    assert prior['decision'] == ('success' if passed else 'negative')
    print('F258 CPU audit', prior['decision'],report, {k:v['both'] for k,v in groups.items()})


if __name__ == '__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
