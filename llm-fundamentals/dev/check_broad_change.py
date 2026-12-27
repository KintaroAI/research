"""Independent F00069 reconstruction using raw prefixes and the entropy identity."""
from hashlib import sha256
import json

import numpy as np

from check_all_phases import restore_source


def independent(rows):
    # Reverse the axes, count each individual within-row event once and then
    # derive both distributions from the entire prefix before / after the window.
    symbols = np.where(rows == 32, 0, rows.astype(np.int64)-96)
    assert symbols.min() >= 0 and symbols.max() <= 26
    pair = 27*symbols[:, 1:]+symbols[:, :-1]
    hist = np.zeros((len(rows), 729), np.int32)
    np.add.at(hist, (np.arange(len(rows))[:, None], pair), 1)
    prefix = np.zeros((len(rows)+1, 27, 27), np.int32)
    np.cumsum(hist.reshape(-1, 27, 27), axis=0, out=prefix[1:])
    np.testing.assert_array_equal(prefix.sum((1,2)), np.arange(len(prefix))*128)

    def entropy(x):
        return -(x*np.log2(np.where(x>0., x, 1.))).sum(1)

    out = np.zeros((len(rows), 27))
    for start in range(513, len(rows)+1, 256):
        stops = np.arange(start, min(start+256, len(rows)+1))
        old = prefix[stops-64].astype(np.float64)
        recent = prefix[stops]-old
        nr, no = recent.sum(1), old.sum(1)
        np.testing.assert_array_equal(nr.sum(1), np.full(len(stops), 8192))
        np.testing.assert_array_equal(no.sum(1), (stops-64)*128)
        recent /= np.where(nr>0., nr, 1.)[:, None, :]
        old /= np.where(no>0., no, 1.)[:, None, :]
        weight = np.zeros_like(nr)
        keep = (nr>0.) & (no>0.)
        weight[keep] = 4./(1./nr[keep]+1./no[keep])
        js = entropy(.5*(recent+old)) - .5*(entropy(recent)+entropy(old))
        out[stops-1] = weight*js
    sums = out.sum(1)
    four = np.partition(out, -4, axis=1)[:, -4:].sum(1)
    return out, np.column_stack([sums, sums-four])


def check_case(rows, name, case, contents, values):
    sham = name in ('SS', 'GG')
    split = 6016 if sham else 6144
    assert case['control'] == sham and case['rows'] == len(rows) == split+128
    assert case['split'] == split and case['chain'] == sha256(rows.tobytes()).hexdigest()
    reference, trace = independent(rows)
    delta = float(np.abs(reference-contents).max())
    total = float(np.abs(trace-values).max())
    assert delta < 1e-7 and total < 1e-7
    reading = {}
    for i, title in enumerate(('All','Broad')):
        metrics = case[title]
        v = trace[:, i]
        for key, lo, hi in (('calibration',512,1024),('before',1024,split),('tail',split,len(rows))):
            peak = v[lo:hi].max()
            assert abs(metrics[key]['value']-peak) < 1e-7
            assert metrics[key]['row'] == lo+1+np.flatnonzero(v[lo:hi] == peak)[0]
        threshold = v[512:1024].max()*1.5
        assert abs(metrics['limit']-threshold) < 1e-7
        crossing = np.flatnonzero(v[1024:]>threshold)+1025
        stored = np.flatnonzero(values[1024:, i]>metrics['limit'])+1025
        np.testing.assert_array_equal(crossing, stored)
        first = int(crossing[0]) if len(crossing) else None
        assert first == metrics['first']
        assert metrics['before_count'] == int((crossing<=split).sum())
        assert metrics['tail_count'] == int((crossing>split).sum())
        assert metrics['delay'] == (None if sham or not first else first-split)
        if first:
            order = sorted(range(27), key=lambda j: -reference[first-1,j])
            top = [' abcdefghijklmnopqrstuvwxyz'[j] for j in order[:4]]
            assert top == metrics['largest_at_first']
        else:
            assert metrics['largest_at_first'] == []
        if sham:
            reason = 'false' if first else 'quiet'
        elif first is None:
            reason = 'missed'
        elif first in range(6145,6273):
            reason = 'detected'
        else:
            reason = 'premature'
        assert metrics['reason'] == reason
        reading[title] = (not first if sham else bool(first and first>6144))
        assert reading[title] == metrics['passed']
    return reading, delta, total


def audit(train, summary, arrays, out):
    expected = dict(ordered=None)
    if summary['stages']['ordered']['passed']['Broad']:
        expected.update(original=2701, trial2811=2811, trial2841=2841)
    assert set(summary['stages']) == set(expected)
    cases = rows_seen = eligible = judged = 0
    worst = summed = 0.
    results = []
    for name, seed in expected.items():
        stage = summary['stages'][name]
        assert stage['seed'] == seed and set(stage['cases']) == {'SG','GS','SS','GG'}
        streams = {k: restore_source(train, k, seed, stage['order'][k]) for k in 'SG'}
        decisions = []
        for key, record in stage['cases'].items():
            if key[0] == key[1]:
                # Independently rebuild the control via a stable sort on membership.
                position = np.arange(6144)
                select = (position >= 3008) & (position < 3136)
                perm = np.argsort(select, kind='stable')
                np.testing.assert_array_equal(np.sort(perm), position)
                np.testing.assert_array_equal(perm[-128:], np.arange(3008,3136))
                rows = streams[key[0]][perm]
            else:
                rows = np.vstack((streams[key[0]], streams[key[1]][:128]))
            tag = name+'-'+key
            verdict, delta, total = check_case(rows, key, record,
                arrays[tag+'-contexts'], arrays[tag+'-scores'])
            decisions.append(verdict)
            cases += 1
            rows_seen += len(rows)
            eligible += len(rows)-1024
            judged += len(rows)-512
            worst, summed = max(worst, delta), max(summed, total)
        stage_result = {k: all(r[k] for r in decisions) for k in ('All','Broad')}
        assert stage_result == stage['passed']
        results.append(stage_result)
    for k in ('All','Broad'):
        positive = all(v[k] for v in results)
        assert positive == summary['opened_pass'][k]
        assert (positive and cases == 16) == summary['passed'][k]
    result = dict(cases=cases, rows=rows_seen, scored_rows=judged, eligible_rows=eligible,
                  max_context_error=worst, max_total_error=summed, crossings_identical=True)
    print('Independent audit', result, flush=True)
    path = out/'audit.json'
    if path.exists():
        assert json.loads(path.read_text()) == result
    else:
        path.write_text(json.dumps(result, indent=2)+'\n')
