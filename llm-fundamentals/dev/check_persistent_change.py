"""Independent F00071 checks from character prefixes and runs of threshold crossings."""
from hashlib import sha256
import json
import re

import numpy as np

import matched_text as text
from check_all_phases import restore_source
from check_broad_change import independent


def restore_extended(original, hashes):
    """Normalize the original raw partitions independently, then gather rows by index."""
    raw = text.read('S')
    story_rows = json.loads(text.read('data03'))[:5000]
    sources = dict(S=raw[:(9*len(raw))//10].decode(),
                   G=' '.join(row['story'] for row in story_rows if row['source']=='GPT-4'))
    result = {}
    offset = np.arange(1024, 7296)*128
    for key, data in sources.items():
        cleaned = re.sub('[^a-z]+', ' ', data.lower()).strip().encode('ascii')
        assert cleaned[:6144*128+1] == original[key]
        values = np.frombuffer(cleaned, dtype=np.uint8)
        rows = values[offset[:,None] + np.arange(129)]
        np.testing.assert_array_equal(rows[1:,0], rows[:-1,-1])
        digest = sha256(rows[0, :1].tobytes()+rows[:, 1:].tobytes()).hexdigest()
        assert digest == hashes[key]
        result[key] = rows
    return result


def streams(train, stage, name, seed):
    if name == 'shifted':
        source = restore_extended(train, stage['order'])
        for key in ('SG','GS','SS','GG'):
            yield key, np.vstack((source[key[0]][:-128], source[key[1]][-128:]))
        return
    source = {k:restore_source(train, k, seed, stage['order'][k]) for k in 'SG'}
    inside = np.arange(6144)
    order = np.argsort((inside >= 3008) & (inside < 3136), kind='stable')
    np.testing.assert_array_equal(np.sort(order), inside)
    for a,b in (('S','G'),('G','S')):
        yield a+b, np.vstack((source[a], source[b][:128]))
        yield a+a, source[a][order]


def judge(detector, trace, original, streak, split, control):
    limit = float(np.max(trace[512:1024])*1.5)
    assert abs(limit-detector['limit']) < 1e-7
    mask = trace > limit
    mask[:1024] = False
    np.testing.assert_array_equal(mask[1024:], original[1024:]>detector['limit'])
    clock = np.arange(len(trace))
    counts = clock - np.maximum.accumulate(np.where(mask, -1, clock))
    np.testing.assert_array_equal(counts, streak)
    # Also require 32 uninterrupted outcomes via a direct convolution.
    hits = np.flatnonzero(np.convolve(mask.astype(int), np.ones(32, int), 'valid') == 32)
    first = int(hits[0])+32 if len(hits) else None
    start = int(hits[0])+1 if len(hits) else None
    assert first == detector['first'] and start == detector['start']
    assert detector['delay'] == (first-split if first and not control else None)
    assert counts.max() == detector['longest']
    assert counts[:len(trace) if control else split].max() == detector['longest_before']
    if control:
        reason = 'quiet' if not first else 'false'
    elif not first:
        reason = 'missed'
    elif first <= split:
        reason = 'premature'
    elif start <= split:
        reason = 'straddled'
    else:
        reason = 'detected'
    assert reason == detector['reason']
    good = reason in ('detected','quiet')
    assert good == detector['passed']
    single = detector['instant']
    inst = int(mask.argmax())+1 if mask.any() else None
    assert inst == single['first']
    assert abs(limit-single['limit']) < 1e-7
    assert single['before_count'] == mask[:split].sum() and single['tail_count'] == mask[split:].sum()
    assert single['passed'] == (not inst if control else bool(inst and inst>split))
    for title, a, b in [('calibration',512,1024),('before',1024,split),('tail',split,len(trace))]:
        i = int(np.argmax(trace[a:b]))+a
        peak = single[title]
        assert i+1 == peak['row'] and abs(peak['value']-trace[i]) < 1e-7
    return good


def audit(train, summary, logs, out):
    names = dict(ordered=None)
    if any(summary['stages']['ordered']['passed'].values()):
        names.update(shifted=None, shuffle2701=2701, shuffle2811=2811, shuffle2841=2841,
                     shuffle2901=2901, shuffle2911=2911)
    assert set(names) == set(summary['stages'])
    rows_seen = cases = shared = 0
    context_error = score_error = 0.
    decisions = {'All':[], 'Broad':[]}
    for name, seed in names.items():
        stage = summary['stages'][name]
        assert stage['seed'] == seed
        assert set(stage['cases']) == {'SG','GS','SS','GG'}
        for key, rows in streams(train, stage, name, seed):
            case = stage['cases'][key]
            assert len(rows) == case['rows'] and case['split'] == len(rows)-128
            assert case['chain'] == sha256(rows.tobytes()).hexdigest()
            assert case['control'] == (key[0] == key[1])
            tag = name+'-'+key
            details, scores = independent(rows)
            ctx = logs[tag+'-contexts']
            trace = logs[tag+'-scores']
            streaks = logs[tag+'-streaks']
            d, e = float(np.abs(ctx-details).max()), float(np.abs(trace-scores).max())
            assert d < 1e-7 and e < 1e-7
            context_error, score_error = max(context_error,d), max(score_error,e)
            for i, key in enumerate(decisions):
                ok = judge(case[key], scores[:, i], trace[:, i], streaks[:, i],
                           len(rows)-128, case['control'])
                decisions[key].append(ok)
            rows_seen += len(rows)
            if name == 'ordered':
                shared += len(rows)
            cases += 1
        assert stage['passed'] == {r:all(vals[-4:]) for r,vals in decisions.items()}
    qualified = {r:len(vals)==28 and all(vals) for r,vals in decisions.items()}
    assert qualified == summary['passed']
    assert summary['recommended'] == ('All' if qualified['All'] else 'Broad' if qualified['Broad'] else None)
    result = dict(rows=rows_seen, cases=cases, archived_rows=shared, max_context_error=context_error,
                  max_total_error=score_error, all_crossings_and_runs_identical=True,
                  qualification=qualified)
    print('Independent audit', result, flush=True)
    target = out/'audit.json'
    if target.exists():
        assert json.loads(target.read_text()) == result
    else:
        target.write_text(json.dumps(result, indent=2)+'\n')
