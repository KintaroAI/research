"""Independent F217 input construction, recount, work and decision from saved scores."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import statistics
import sys

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def restore(rows):
    """Build the 2K suffixes directly from the source on a standalone audit."""
    path = Path(__file__).resolve().parent/'data/tinystories/TinyStories_all_data/data01.json'
    corpus = read(path)
    x = np.zeros((len(rows), 2, 2, 2048), dtype=np.uint8)
    for i,r in enumerate(rows):
        text = corpus[r['index']]['story'].strip()
        assert sha256(' '.join(text.casefold().split()).encode()).hexdigest() == r['doc']
        t, f = r['target'], r['first']
        original = r['pair'][r['original']].encode()
        raw = text.encode()
        assert raw[f:f+len(original)] == raw[t:t+len(original)] == original
        for j, first in enumerate(r['pair']):
            for k, last in enumerate(r['pair']):
                value = raw[:f]+first.encode()+raw[f+len(original):t]+last.encode()
                x[i, j, k, :len(value)] = np.frombuffer(value, dtype='u1')
    return x


def check_inputs(rows, original, shifted, report, stream, start=512):
    """Hash each completed row in physical batch order, independent of torch.cat."""
    assert len(rows) == len(shifted) == len(original)
    h = sha256()
    errors = []
    for i, r in enumerate(rows):
        lo = (start+i)*8192
        prefix = bytes(report[lo:lo+6142])+b'\n\n'
        assert len(prefix) == 6144
        words = Counter(re.findall(rb'[0-9a-z_]+', prefix.lower()))
        counts = [words[name.encode().lower()] for name in r['pair']]
        row = shifted[i]
        f, t, gap = row['first'], row['target'], r['gap']
        assert row == {**r, 'first':r['first']+6144, 'target':r['target']+6144,
                       'prefix_counts':counts, 'report_row':start+i}
        assert 6144 <= f < t and t+4 <= 8192
        assert (f % 128, t % 128) == (r['first'] % 128, r['target'] % 128)
        for j, a in enumerate(r['pair']):
            for k, b in enumerate(r['pair']):
                x = prefix+bytes(original[i, j, k])
                h.update(x)
                ok = (len(x) == 8192 and len(a) == len(b) and f+len(a)+gap == t
                      and x[f:f+len(a)] == a.encode() and x[t:t+len(b)] == b.encode()
                      and not any(x[t+len(b):]))
                errors.append(int(not ok))
    if sum(errors) or h.hexdigest() != stream:
        raise ValueError('F217 shifted bytes or labels differ from independent reconstruction')
    return errors


def check_stats(stats, scores, rows):
    assert len(scores) == stats['n'] == len(rows)
    if len(rows) == 0:
        assert stats == {'n':0}
        return
    assert np.isfinite(scores).all()
    margins = [(a-b, d-c) for (a,b),(c,d) in scores]
    effects = [(a+b)*.5 for a,b in margins]
    def credit(x):
        return 1 if x > 0 else 0 if x < 0 else .5
    expected = dict(both=sum(min(z)>0 for z in margins),
                    reversed=sum(max(z)<0 for z in margins),
                    positive=sum(e>0 for e in effects),
                    median=statistics.median(effects), mean=statistics.mean(effects),
                    accuracy=statistics.mean(credit(d) for z in margins for d in z),
                    original=statistics.mean(credit(z[r['original']]) for z,r in zip(margins, rows)),
                    correct_bits=-statistics.mean((a+d)/2 for (a,b),(c,d) in scores),
                    other_bits=-statistics.mean((b+c)/2 for (a,b),(c,d) in scores))
    for k,v in expected.items():
        assert math.isclose(v, stats[k], abs_tol=1e-10, rel_tol=0), (k,v,stats[k])


def interval(a, b, ix):
    flips = []
    for x,y in zip(a,b,strict=True):
        def hit(z):
            (p,q),(r,s) = z
            return int(p > q and s > r)
        flips.append((hit(x), hit(y)))
    d = np.array([x-y for x,y in flips])
    return dict(won=flips.count((1,0)), lost=flips.count((0,1)), shared=flips.count((1,1)),
                gain=sum(d).item()/len(d), ci=np.quantile(d[ix].sum(1)/len(d), [.025,.975]).tolist())


def check_record(r, old, rows, ix):
    assert len(r['scores']) == len(rows) == 256
    assert all(math.isfinite(r['timing'][k]) and r['timing'][k] > 0 for k in ('peak_mib','seconds'))
    for label, start in [('medium',0), ('far',128)]:
        data = r[label]
        window = slice(start,start+128)
        stories, x, y = rows[window], r['scores'][window], old['scores'][window]
        check_stats(data, x, stories)
        check_stats(data['unshifted'], y, stories)
        assert data['versus_original'] == interval(x,y,ix)
        parts = {k:[] for k in ('same','different','prior','clear')}
        for j, row in enumerate(stories):
            a, b = row['pair']
            parts['same' if a[0] == b[0] else 'different'].append(j)
            parts['prior' if sum(row['prefix_counts']) else 'clear'].append(j)
        for key, jj in parts.items():
            check_stats(data['splits'][key], [x[j] for j in jj], [stories[j] for j in jj])


def check_decision(data, ix):
    passed = {'Search':[], 'Local':[]}
    for seed in ('1461','1462'):
        records = data['results'][seed]
        dense = records['Dense']['medium']
        assert dense['both'] >= 32 and dense['median'] > 0
        for path in passed:
            ask = records[path+'Ask']
            for label, index in [('medium',slice(128)), ('far',slice(128,256))]:
                s = data['summary']['starts'][seed][path][label]
                n = records['Dense'][label]['both']
                assert s['fraction'] == (ask[label]['both']/n if n else None)
                for arm in ('Dense',path+'Base',path+'Stale'):
                    assert s[arm] == interval(ask['scores'][index], records[arm]['scores'][index], ix)
                if label == 'medium':
                    gates = dict(recall=s['fraction'] >= .8, effect=ask[label]['median'] > 0,
                                 base=s[path+'Base']['ci'][0] > 0, stale=s[path+'Stale']['ci'][0] > 0)
                    assert s['gates'] == gates and s['passed'] == all(gates.values())
                    passed[path].append(s['passed'])
    for path, key in [('Local','decision'), ('Search','search')]:
        assert data['summary'][key] == ('success' if all(passed[path]) else 'negative')


def check_work(work, rows):
    """Count beam width from boundary bits, without the search code or model."""
    n = 8192
    local = sum(i+1-max(0, i//128*128-128) for i in range(n))
    valid = local
    total = 256*n
    visited = ranks = 0
    for tile in range(0,n,32):
        older = max(0, tile//128-1)*128
        keep = available = 0
        for bit in range(13,4,-1):
            active = 2*keep + ((older >> bit) & 1)
            padded = 2*available+1
            visited += active
            ranks += padded
            keep, available = min(4,active), min(4,padded)
            valid += 32*16*(active-keep)
            total += 32*16*(padded-available)
        valid += 32*32*keep
        total += 32*32*available
    routine = work['regular']
    assert routine['Search'] == dict(legal=valid, allocated=total, visited=visited, rank_slots=ranks)
    assert routine['Local'] == dict(legal=local, allocated=128**2+63*128*256, visited=0, rank_slots=0)
    assert routine['Dense'] == dict(legal=n*(n+1)//2, allocated=n*n, visited=0, rank_slots=0)
    for a,offset,m in [('Ask',0,4), ('Stale',-64,4), ('Base',0,0)]:
        costs = [m*(r['target']+offset)+m*(m-1)//2 for r in rows]
        by_gap = dict(medium=statistics.mean(costs[:128]), far=statistics.mean(costs[128:]))
        assert work['retry'][a] == dict(legal=statistics.mean(costs), allocated=m*n, by_gap=by_gap)
    assert (work['cache_bytes'], work['batch'], work['sequences'], work['layers'], work['heads']) == (
        64*1024**2, 8, 1024, 4, 4)


def audit(out, cache, prior, reference, original=None):
    if not __debug__:
        raise RuntimeError('checks required')
    setup = read(out/'setup.json')
    data = read(out/'scores.json')
    old = read(reference/'verified.json')
    assert sha(out/'setup.json') == data['setup']
    assert sha(reference/'verified.json') == setup['original'] == sha(reference/'scores.json')
    assert sha(out/'dense.json') == setup['dense']
    assert sha(prior/'setup.json') == setup['fixture']
    assert sha(cache/'report.bin') == setup['report']
    base = read(prior/'setup.json')['rows'][256:512]
    rows = setup['rows']
    if original is None:
        original = restore(base)
    checks = check_inputs(base, original, rows, (cache/'report.bin').read_bytes(), setup['stream'])
    assert len(checks) == 1024 and not any(checks)
    for label, story in [('medium',rows[:128]), ('far',rows[128:])]:
        a,b = zip(*(r['prefix_counts'] for r in story))
        counts = Counter((v>0,w>0) for v,w in zip(a,b))
        assert setup['groups'][label] == dict(neither=counts[False,False], only_a=counts[True,False],
                                             only_b=counts[False,True], both=counts[True,True],
                                             occurrences=[sum(a),sum(b)])
    dense = read(out/'dense.json')
    ix = np.random.default_rng(217).integers(128, size=(5000,128))
    assert set(data['results']) == {'1461','1462'}
    for seed, arms in data['results'].items():
        assert set(arms) == {'Dense','LocalAsk','LocalBase','LocalStale','SearchAsk','SearchBase','SearchStale'}
        assert arms['Dense'] == dense[seed]
        for label, rec in arms.items():
            check_record(rec, old['results'][seed][label], rows, ix)
    check_decision(data, ix)
    check_work(data['work'], rows)
    return dict(scores=sha(out/'scores.json'), variants=len(checks), fits=14,
                decision=data['summary']['decision'], search=data['summary']['search'])


if __name__ == '__main__':
    folder, *inputs = map(Path, sys.argv[1:])
    report = audit(folder, *inputs)
    assert sha(folder/'verified.json') == report['scores']
    assert read(folder/'audit.json') == report
    print(json.dumps(report))
