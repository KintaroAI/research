"""F00066 viewer. Reconstruct the contributions of individual transitions after scoring."""
import json
from pathlib import Path

import numpy as np

from check_all_phases import restore_source
import matched_text as text

ALPHABET = ' abcdefghijklmnopqrstuvwxyz'


def contributions(rows, records):
    """Decompose recorded validation gains. No additional selection or forecasts."""
    letters = np.where(rows == 32, 0, rows.astype(int)-96)
    ids = letters[:, :-1]*27 + letters[:, 1:]
    hist = np.zeros((len(rows), 729), np.int32)
    np.add.at(hist, (np.arange(len(rows))[:, None], ids), 1)
    prefix = np.vstack((np.zeros(729), hist.cumsum(0)))
    for case in records:
        if not case['length']:
            continue
        start = case['birth']-1
        initial = prefix[start]+.5
        stable = prefix[case['freeze']]+.5
        fast = 512*initial/initial.sum() + (stable-initial)
        i = case['test_start']-1
        counts = prefix[i+case['length']]-prefix[i]
        p, q = [x/np.repeat(x.reshape(27, 27).sum(axis=1), 27) for x in (fast, stable)]
        pieces = counts*np.log2(p/q)
        assert abs(pieces.sum()-case['test'][-1]) < 1e-7
        top = []
        for index in (int(pieces.argmax()), int(pieces.argmin())):
            old, new = divmod(index, 27)
            top.append(dict(pair=ALPHABET[old]+ALPHABET[new], count=int(counts[index]),
                            fast=float(p[index]), slow=float(q[index]), bits=float(pieces[index])))
        case['parts'] = top


def render(out):
    report = json.loads((out/'summary.json').read_text())
    train, _, meta = text.corpora()
    assert report['data'] == meta
    data = dict(passed=report['passed'], cases={})
    with np.load(out/'scores.npz', allow_pickle=False) as archive:
        for name, stage in report['stages'].items():
            rows = {k: restore_source(train, k, stage['seed'], stage['order'][k]) for k in 'SG'}
            for key, result in stage['cases'].items():
                tag = name+'-'+key
                learning = archive[tag+'-learning']
                later = archive[tag+'-later']
                for c in result['candidates']:
                    i = c['birth']-1
                    ages = np.arange(min(32, len(learning)-i))
                    c['learn'] = learning[i+ages, ages].tolist()
                    c['test'] = later[i, :c['length']].tolist()
                    if c['status'] != 'pending':
                        assert c['test'][-1] == c['transfer']
                    assert max(c['learn']) == c['peak']
                    assert i+int(np.flatnonzero(np.asarray(c['learn']) > 64)[0])+1 == c['crossing']
                source = np.vstack((rows[key[0]], rows[key[1]][:128]))
                contributions(source, result['candidates'])
                data['cases'][tag] = result
    payload = json.dumps(data, separators=(',', ':'), allow_nan=False)
    template = Path(__file__).with_name('delayed_check.html.in').read_text()
    assert '</' not in payload and template.count('/*DATA*/') == 1
    (out/'comparison.html').write_text(template.replace('/*DATA*/', payload))
