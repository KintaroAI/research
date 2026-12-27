"""F00075 audit. Rebuild independent story streams from raw bytes, then count by prefix."""
from hashlib import sha256
import json
import re

import numpy as np
import torch

import matched_text as text
from check_broad_change import independent


def digest(raw):
    return sha256(raw).hexdigest()


def clean(base, continuation, report):
    """Brute force all overlapping 128-byte starts, independently of F00033's anchor search."""
    seen = {base[i:i+128] for i in range(len(base)-127)}
    ids = np.arange((len(continuation)-1)//128)
    excluded = []
    steps = 0
    while True:
        assert len(ids)>=6144
        batch = ids[:6144]
        candidate = continuation[:1] + b''.join(continuation[1+128*j:129+128*j] for j in batch)
        touched = set()
        for i in range(len(candidate)-127):
            if candidate[i:i+128] in seen:
                touched.add(max(0,i-1)//128)
                touched.add((i+126)//128)
        if not touched:
            break
        remove = batch[sorted(touched)]
        assert remove.tolist() == report['exclusions'][steps]['blocks']
        excluded.extend(remove.tolist())
        ids = ids[~np.isin(ids, remove)]
        steps += 1
    assert steps == len(report['exclusions'])
    assert sorted(excluded) == report['excluded_blocks'] and len(excluded) == report['excluded_count']
    return candidate


def streams(meta):
    raw = json.loads(text.read('data03'))[:5000]
    source = {}
    for name, label, skip in [('G','GPT-4',8192), ('H','GPT-3.5',6272)]:
        words = ' '.join(row['story'] for row in raw if row['source'] == label)
        tape = re.sub('[^a-z]+',' ',words.lower()).strip().encode('ascii')
        info = meta[name]
        assert digest(tape) == info['complete'] and skip == info['skip']
        first = tape[:128*6144+1]
        assert digest(first) == info['first']
        later = clean(first, tape[skip*128:], info['exclusion'])
        assert digest(later) == info['after'] and len(later) == len(first)
        source[name],source['later'+name] = first,later
    # Natural cross-source repetitions are retained for exact correspondence
    # with F00068. Check that every recorded cross-source match is real.
    for a,b,k,c,d in meta['natural_overlap']:
        assert k == 'G' and b-a>=128 and source['H'][a:b] == source['G'][c:d]
    return source


def permute(source, seed, info):
    assert seed == info['seed']
    index = np.arange(6144) if seed is None else torch.randperm(
        6144, generator=torch.Generator().manual_seed(seed)).numpy()
    assert digest((index*128).tobytes()) == info['starts']
    rows = np.frombuffer(source, np.uint8)[128*index[:, None]+np.arange(129)]
    assert digest(rows.tobytes()) == info['chain']
    return rows


def inputs(raw, seed, info):
    cases = {}
    for i, name in enumerate('GH'):
        shifted = seed+i if seed is not None else None
        normal = seed+i+10 if seed is not None else None
        drift = 2712+i if seed is None else None
        cases[name] = permute(raw[name],shifted,info[name])
        cases['late'+name] = permute(raw['later'+name],normal,info['later'+name])
        cases['drift'+name] = permute(raw['later'+name],drift,info['drift'+name])
    return cases


def recount(rows, case, values, altered, drift):
    _, all_scores = independent(rows)
    scores = all_scores[:,0]
    max_diff = float(np.abs(scores-values[:,0]).max())
    assert max_diff < 1e-7
    threshold = float(1.5*np.max(scores[512:1024]))
    assert abs(threshold-case['limit']) < 1e-7
    hits = scores > threshold
    hits[:1024] = False
    counts = np.arange(len(rows))
    counts -= np.maximum.accumulate(np.where(hits,-1,counts))
    np.testing.assert_array_equal(counts, values[:,1])
    assert case['target'] == altered and case['drift'] == drift
    assert case['longest_false'] == counts[:6144 if altered else 12288].max()
    for i, (a,b) in enumerate([(0,6144),(6144,6272),(6272,12288)]):
        block = case['blocks'][i]
        peak = int(scores[a:b].argmax())+a
        longest = int(counts[a:b].argmax())+a
        assert abs(block['margin']-(scores[peak]-threshold)) < 1e-7
        assert block['peak_row'] == peak+1 and abs(block['peak']-scores[peak]) < 1e-7
        assert block['duration'] == counts[longest]
        assert block['duration_row'] == (longest+1 if counts[longest] else None)
        assert block['above'] == int(hits[a:b].sum())
    # Locate complete runs directly, including possible runs spanning the change.
    complete = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(hits,32).all(axis=1))
    start = int(complete[0])+1 if len(complete) else None
    first = start+31 if start else None
    assert case['start']==start and case['first']==first
    assert case['remaining'] == (12288-first if first else 0)
    assert case['delay'] == (first-6144 if first else None)

    def status(end):
        if first is None or first>end:
            return 'missed' if altered else 'quiet'
        if first<=6144:
            return 'premature'
        if not altered:
            return 'unwanted'
        if start<=6144:
            return 'mixed'
        if start>6241:
            return 'late'
        return 'detected'

    assert case['reason']==status(12288) and case['through128']==status(6272)
    passed = bool(start and 6145<=start<=6241) if altered else first is None
    assert case['passed'] == passed
    return passed,max_diff


def audit(results, logs, out):
    raw = streams(results['data'])
    worst = 0.
    arms = {'GH':'H', 'GX':'H','HG':'G','GG':'lateG','HH':'lateH','HX':'lateH',
            'GG-drift':'driftG','HH-drift':'driftH'}
    total = 0
    verdicts = []
    for name, seed in [('ordered', None), ('original', 2702), ('fresh',3002)]:
        stage = results['stages'][name]
        assert set(stage['cases']) == set(arms)
        ordered = inputs(raw, seed, stage['order'])
        decisions = {}
        for key, target in arms.items():
            case = stage['cases'][key]
            altered = key in ('GX','HX')
            suffix = ordered[target]
            if altered:
                suffix = np.where(suffix==97,101,np.where(suffix==101,97,suffix)).astype(np.uint8)
                changed = int((suffix[:,1:]!=ordered[target][:,1:]).sum())
                assert changed == stage['changed'][key]
            assert digest(suffix.tobytes()) == case['chain']
            stream = np.vstack((ordered[key[0]],suffix))
            assert stream.shape == (12288,129)
            trace = np.vstack((logs[name+'-'+key[0]+'-prefix'],logs[name+'-'+key+'-tail']))
            ok, delta = recount(stream, case, trace, altered, target.startswith('drift'))
            decisions[key] = ok
            worst = max(worst,delta)
            total += len(stream)
        matched = all(v for k,v in decisions.items() if '-' not in k)
        drift = all(v for k,v in decisions.items() if '-' in k)
        assert stage['matched']==matched and stage['drift']==drift
        verdicts.append((matched,drift))
    assert set(results['stages']) == {'ordered','original','fresh'}
    # Diagnostic. Once 64 new excerpts fill the window, the older reference
    # has absorbed the entire prefix, regardless of its permutation. Test
    # whether matching continuations now give identical raw scores.
    for key in ('GG','HH'):
        for a,b,c,d in [('ordered',key,'original',key+'-drift'),
                        ('ordered',key,'fresh',key+'-drift'),
                        ('ordered',key+'-drift','original',key)]:
            left = results['stages'][a]['cases'][b]
            right = results['stages'][c]['cases'][d]
            assert left['chain'] == right['chain']
            scores = logs[a+'-'+b+'-tail'][63:,0]
            np.testing.assert_array_equal(scores, logs[c+'-'+d+'-tail'][63:,0])
            assert scores.max() == left['blocks'][2]['peak']
            assert left['limit'] > right['limit']
    for j,k in enumerate(('matched','drift')):
        assert results[k] == all(v[j] for v in verdicts)
    assert results['passed']==all(all(v) for v in verdicts)
    result = dict(rows_with_repeated_prefixes=total,unique_computation_rows=30*6144,
                 cases=24, max_score_error=worst, all_crossings_matched=True,
                 all_swaps_matched=True, disjoint_later_slices=True)
    print('Independent audit',result,flush=True)
    path = out/'audit.json'
    if path.exists():
        assert json.loads(path.read_text()) == result
    else:
        path.write_text(json.dumps(result, indent=2)+'\n')
