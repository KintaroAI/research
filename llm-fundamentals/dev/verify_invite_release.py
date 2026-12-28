"""F138. Independently replay calls and six online release states from frozen loss arrays."""
from hashlib import sha256
from html.parser import HTMLParser
import json
import math
from pathlib import Path
from statistics import fmean, stdev
import sys

import numpy as np

REFERENCE = 'bfe43c7e7a07604d9c2a89bcc244869069621f700ed3784e16b821186f152ebe'
RULES = ['Always', 'Rouse', 'Agree', 'Prefix', 'Rouse + Agree', 'Rouse + Prefix']
LOG = math.log(2)


def sequential(test, busy, calls):
    """Commit after observing each target. Track work as each prediction is made."""
    n = len(test)
    costs = np.full((6,n), 64)
    chosen = np.full((6,n), -1)
    scores = np.zeros((6,n))
    shared = np.zeros((6,n), int)
    unused_margin = np.zeros((6,n))
    prefix = test[:,:32].astype(float).sum(1)
    pick = (prefix[:,1] < prefix[:,0]).astype(int)
    chosen[3] = chosen[5] = pick
    for j in (1,4,5):
        chosen[j, ~calls] = busy
        costs[j, ~calls] = 32
    logshare = np.full((n,2), -LOG)
    for t, obs in enumerate(test[:,32:].transpose(1,0,2).astype(float), 1):
        active = chosen == -1
        joint = logshare-obs
        mix = np.logaddexp(joint[:,0],joint[:,1])
        scores += np.where(active, -mix, np.where(chosen==1, obs[:,1], obs[:,0]))
        shared += active
        costs += 1+active
        diff = obs[:,0]-obs[:,1]
        unused_margin += np.where(active, 0, np.where(chosen==1,-diff,diff))
        logshare = joint-mix[:,None]
        advantage = logshare[:,1]-logshare[:,0]
        release = np.where(pick==1, advantage, -advantage) >= math.log(256)
        if t < 96:
            for j in (2,4):
                mask = release & active[j]
                chosen[j,mask] = pick[mask]
    return dict(bpc=scores/(96*LOG), forecasts=costs, kept=chosen, dual=shared, wrong=unused_margin>0)


def assert_number(x, y):
    assert math.isfinite(x) and abs(x-y)<1e-11, (x,y)


def check_scores(trial, states, expected):
    assert list(trial['rules']) == RULES
    for k, x in expected.items():
        if k == 'bpc':
            np.testing.assert_allclose(states[k],x,rtol=0,atol=1e-11)
        else:
            np.testing.assert_array_equal(states[k],x)
    for j, name in enumerate(RULES):
        method = trial['rules'][name]
        work = int(expected['forecasts'][j].sum())
        assert method['cost'] == work
        assert_number(method['saved'], (259072-work)/259072)
        good = True
        for style, mask in [('story', slice(506)), ('play', slice(506,None))]:
            scores = expected['bpc'][:,mask]
            result = method[style]
            target = fmean(scores[j])
            assert_number(result['bpc'], target)
            assert_number(result['gap'], target-fmean(scores[0]))
            assert_number(result['release'], target-fmean(scores[1 if j in (1,4,5) else 0]))
            assert result['forecasts'] == expected['forecasts'][j,mask].sum()
            assert result['dual'] == expected['dual'][j,mask].sum()
            assert result['both'] == np.count_nonzero(expected['dual'][j,mask]==96)
            assert result['lost'] == np.count_nonzero(expected['wrong'][j,mask])
            good &= target <= fmean(scores[0])+.03
        cheap = work <= .65*259072
        assert method['quality'] is good and method['work'] is cheap
        assert method['passed'] is (good and cheap)


class Panels(HTMLParser):
    def __init__(self):
        super().__init__()
        self.cells = []
        self.record = False
        self.n = 0
        self.summaries = 0

    def handle_starttag(self, tag, attrs):
        assert tag not in ('script','link','iframe') and 'src' not in dict(attrs)
        if tag == 'td':
            self.record = True
        self.n += int(tag=='details')
        self.summaries += int(tag=='summary')

    def handle_data(self, text):
        if self.record:
            self.cells.append(text)

    def handle_endtag(self, tag):
        if tag == 'td':
            self.record = False


def check_page(html, data):
    parser = Panels()
    parser.feed(html)
    parser.close()
    assert parser.n == parser.summaries == 12
    expected = []
    for key in RULES:
        trials = [d['rules'][key] for d in data['cases'].values()]
        worst = max(max(r['story']['gap'],r['play']['gap']) for r in trials)
        saved = min(r['saved'] for r in trials)
        expected += [f'{worst:+.5f}',f'{saved:.2%}',str(data['passes'][key])+'/12']
    for trial in data['cases'].values():
        for key in RULES:
            record = trial['rules'][key]
            for style in ('story','play'):
                row = record[style]
                expected.extend([format(row['bpc'],'.5f'),format(row['gap'],'+.5f')])
            expected.extend([format(record['cost'],','),format(record['saved'],'.2%'),
                             'Yes' if record['passed'] else 'No'])
        for key in RULES[-2:]:
            expected.extend(format(trial['rules'][key][s]['release'],'+.5f') for s in ('story','play'))
    assert parser.cells == expected
    print('Verified 12 native disclosures and', len(expected), 'table cells')


def audit(prior, reference, out):
    results = json.loads((out/'summary.json').read_text())
    records = np.load(out/'rows.npy')
    assert records.shape == (12, 6, 1012)
    assert list(results['cases']) == [f'{k:02}' for k in range(12)]
    path = reference/'passages.npz'
    assert sha256(path.read_bytes()).hexdigest() == REFERENCE
    with np.load(path) as r:
        calls, prefix, mix, rouse = (r[key] for key in ('called','prefix','Always','Rouse'))
    assert calls.shape == (12,1012)
    for i,(key,trial) in enumerate(results['cases'].items()):
        folder = prior/key/('03' if i%2 else '02')/'Fresh/Twice'
        raw = np.load(folder/'test_16384.npy')
        with np.load(folder/'trace.npz') as trace:
            live = trace['online'][15360:].astype(float)
            writes = trace['updates'][15360:]
        assert live.shape == (1024,128,2) and raw.shape == (1012,128,2)
        assert min(live.min(),raw.min()) >= 0 and np.isfinite(live).all() and np.isfinite(raw).all()
        winners = live.sum(1).argmin(1)
        np.testing.assert_array_equal(writes, winners)
        busy = int(np.bincount(winners).argmax())
        assert busy == trial['busy']
        # Rebuild the test one prefix at a time using stdlib summation.
        def prefixes(x):
            return [math.fsum(v)/(LOG*32) for v in x[:,:32,busy]]
        history = prefixes(live)
        cutoff = fmean(history)+stdev(history)
        assert_number(cutoff, trial['threshold'])
        x = np.asarray(prefixes(raw))
        mask = x > cutoff
        np.testing.assert_allclose(prefix[i],x,atol=1e-12,rtol=0)
        np.testing.assert_array_equal(mask,calls[i])
        assert mask[:506].sum() == trial['story_calls'] and mask[506:].sum() == trial['play_calls']
        replay = sequential(raw,busy,mask)
        check_scores(trial, records[i], replay)
        for k, expected in enumerate([mix[i],rouse[i]]):
            np.testing.assert_allclose(replay['bpc'][k],expected,atol=1e-11,rtol=0)
        print(key, 'all six decisions, F137 invitations, costs and scores verified')
    assert results['passes'] == {k:sum(x['rules'][k]['passed'] for x in results['cases'].values())
                                 for k in RULES}
    check_page((out/'comparison.html').read_text(),results)


def compare(a,b):
    files = {'rows.npy','summary.json','comparison.html'}
    for root in a,b:
        assert {p.name for p in root.iterdir()} == files
    for f in sorted(files):
        assert not (a/f).samefile(b/f)
        assert (a/f).read_bytes() == (b/f).read_bytes()
        print('Byte identical', f, sha256((a/f).read_bytes()).hexdigest())


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Enable assertions')
    if sys.argv[1] == '--compare':
        compare(*map(Path, sys.argv[2:]))
    else:
        audit(*map(Path, sys.argv[1:]))
