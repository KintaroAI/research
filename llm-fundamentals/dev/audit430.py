"""F430 CPU self-review. Independently rebuild the windows, competitions, refusals and effects."""
import sys
from pathlib import Path
from hashlib import sha256

import numpy as np
from audit257 import digest, load


eq = np.testing.assert_array_equal
METHODS = ('Lexical', 'Learned', 'Mixed', 'Shift')
SCOPES = ('Present', 'Missing')


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1e-11, rtol=0)


def read_panel(root, a):
    corpus = root/'exp_00257/001_corpus'
    words = [bytes.fromhex(x) for x in load(corpus/'pieces.json')]
    s = np.memmap(corpus/'report.bin', mode='r', dtype='<u2')
    allow = np.array([any(bytes([c]).isalpha() for c in w) for w in words])
    eq(a['letters'], allow)
    # Reconstruct full bytes so tokens with one newline plus spaces are handled literally.
    full = b''.join(words[t] for t in s)
    ends = np.cumsum(np.array([len(x) for x in words])[s])
    marked = np.zeros(len(s), bool)
    offset = full.find(b'\n\n')
    while offset >= 0:
        pos, stop = np.searchsorted(ends, [offset, offset+1], side='right')
        marked[pos:stop+1] = True
        offset = full.find(b'\n\n', offset+1)
    ids = np.flatnonzero(marked)
    blocked = np.zeros(len(s), bool)
    with np.load(root/'exp_00425/001_indirect/records.npz') as z:
        old = set(z['loc'])
    for r in range(2048):
        start = r*768
        blocked[start:start+(128 if r in old else 64)] = True
    rng = np.random.default_rng(4301)
    begin, chosen = 0, []
    breaks = []
    for run in np.split(ids, np.flatnonzero(np.diff(ids) != 1)+1):
        breaks.append((run[0], run[-1]+1))
    for end, after in breaks+[(len(s), len(s))]:
        if end-begin >= 128 and not blocked[begin:end].any():
            start = begin+rng.integers(0, end-begin-127)
            row = s[start:start+96].tolist()
            chunks = {tuple(row[j:j+4]) for j in range(61)}
            if not any(tuple(row[j:j+4]) in chunks for j in range(64, 93)):
                chosen.append(start)
        begin = after
    assert len(chosen) == 5696
    phrases = {s[j:j+16].tobytes() for i in chosen for j in range(i, i+49)}
    eligible = [i for i in chosen if not any(s[j:j+16].tobytes() in phrases
                                           for j in range(i+64, i+81))]
    assert len(eligible) == 5690
    slots = rng.permutation(eligible)[:4096]
    eq(a['starts'], slots)
    text = np.stack([s[j:j+128] for j in slots])
    eq(a['text'], text)
    eq(a['absent'], [~np.isin(row[96:], row[:64]) for row in text])
    assert a['wire'].shape == (4096, 1024) and a['wire'].dtype == np.uint8


def unit(x):
    v = x.astype('f8').sum(1)
    return v/np.sqrt((v*v).sum(1))[:, None]


def lexical(queries, records, letters):
    index = {}
    for r, row in enumerate(records):
        for token in set(row):
            if letters[token]:
                index.setdefault(token, []).append(r)
    scores = np.zeros((1024, 1024))
    for i, row in enumerate(queries):
        for token in sorted(set(row)):
            chosen = index.get(token, [])
            scores[i, chosen] += np.log(1025/(1+len(chosen)))
    return scores


def first(scores):
    x = scores.copy()
    result = []
    for _ in range(8):
        win = x.argmax(1)
        result.append(win)
        x[np.arange(len(win)), win] = -np.inf
    return np.stack(result, axis=1)


def rebuild(a, setup):
    q, k = unit(a['query']), unit(a['keys'])
    assert q.shape == k.shape == (4096, 128)
    for b in range(4):
        src = slice(1024*b, 1024*(b+1))
        for other in (b, b ^ 1):
            offset = 1024*other
            bank = slice(offset, offset+1024)
            old = a['archive'][bank]
            lex = first(lexical(a['text'][src, 64:96], old, a['letters']))+offset
            learned = first(q[src] @ k[bank].T)+offset
            if other == b:
                for date in (0, 1):
                    idx = np.arange(date, 1024, 2)
                    g = setup['groups'][2*b+date]
                    assert g['date'] == date and g['bank'] == b
                    assert g['exact'] == np.all(old[idx] == a['text'][idx+offset, :64], 1).sum()
                    for label, slots in [('Lexical', lex), ('Learned', learned)]:
                        row = slots[idx]-offset
                        assert g[label] == np.count_nonzero(row == idx[:, None])
                        assert g[label+'Damaged'] == np.count_nonzero((row+1) % 1024 == idx[:, None])
                    for tag in ('Located', 'Recent', 'Wrong'):
                        close(g[tag], cost(a[tag][idx+offset]).mean())
            if b < 2 and other == b:
                continue
            scope = 'Cal' if b < 2 else ('Present' if other == b else 'Missing')
            out = slice((b % 2)*1024, (b % 2+1)*1024)
            eq(a[scope+'LexicalList'][out], lex)
            eq(a[scope+'LearnedList'][out], learned)
            for policy, shift in [('Mixed', 0), ('Shift', 1)]:
                rows = []
                for i, lst in enumerate(lex):
                    new = list(lst[:6])
                    for item in learned[i-shift]:
                        if item not in new:
                            new.append(item)
                        if len(new) == 8:
                            break
                    assert len(new) == len(set(new)) == 8
                    rows.append(new)
                eq(a[scope+policy+'List'][out], rows)


def cost(y):
    assert np.isfinite(y).all()
    x = (y.astype('f8') @ np.array([1., -1.]))*np.log2(np.e)
    assert x.min() > -1e-5
    return x


def recalculate(a, result):
    recent = cost(a['Recent'][2048:])
    unseen = a['absent'][2048:]
    close(result['base']['recent'], recent.mean())
    close(result['base']['novel'], recent[unseen].mean())
    for name in ('Located', 'Wrong'):
        close(result['base'][name], cost(a[name][2048:]).mean())
    per, found = {}, {}
    truth = np.arange(2048, 4096)
    for method in METHODS:
        for view in ('Cal', 'Missing', 'Present'):
            label = view+method
            lst = a[label+'List']
            scores = cost(a[label+'Price']).sum(2)
            order = np.argsort(scores, axis=1, kind='stable')
            selected = lst[np.arange(2048), order[:, 0]]
            eq(a[label+'Choice'], selected)
            low = np.take_along_axis(scores, order[:, :2], axis=1)
            gap = low[:, 1]-low[:, 0]
            close(a[label+'Margin'], gap)
            if view == 'Cal':
                threshold = np.sort(gap)[-103]
                close(a[method+'Cutoff'], threshold)
                close(result['cutoffs'][method]['bits'], threshold)
                assert (gap > threshold).sum() == result['cutoffs'][method]['calibrated'] <= 102
                continue
            admitted = gap > threshold
            expense = cost(a[label+'Future'])
            guarded = recent.copy()
            guarded[admitted] = expense[admitted]
            per[label] = guarded.mean(1)
            per[label+'Always'] = expense.mean(1)
            found[label] = np.sum(lst == truth[:, None], axis=1).astype('f8')
            ok = selected == truth
            for group, ix in [('All', slice(None)), ('Old', slice(0, None, 2)),
                              ('Middle', slice(1, None, 2))]:
                v = result['views'][label][group]
                gate, right = admitted[ix], ok[ix]
                assert v['count'] == len(gate)
                assert v['offered'] == found[label][ix].sum()
                assert v['chosen'] == right.sum()
                assert v['admitted'] == gate.sum()
                assert v['right'] == right[gate].sum()
                assert v['wrong'] == np.count_nonzero(~right[gate])
                close(v['gated'], guarded[ix].mean())
                close(v['always'], expense[ix].mean())
                close(v['novel'], guarded[ix][unseen[ix]].mean())
                close(v['positions'], np.where(gate, 887, 823).mean())
    return recent.mean(1), per, found


def decision(result, recent, per, found):
    changes = {}
    for key in per:
        if key.endswith('Always'):
            continue
        changes[key+'Gain'] = recent-per[key]
        changes[key+'Always'] = recent-per[key+'Always']
        changes[key+'Refusal'] = per[key+'Always']-per[key]
    for x in ('Present', 'Missing'):
        for alt in ('Learned', 'Lexical', 'Shift'):
            m = x+'Mixed-'+alt
            for suffix in ('', 'Always'):
                changes[m+suffix] = per[x+alt+suffix]-per[x+'Mixed'+suffix]
            if x == 'Present':
                changes[m+'Offered'] = found[x+'Mixed']-found[x+alt]
    assert set(changes) == set(result['effects'])
    point, lower = {}, {}
    for name, arr in changes.items():
        record = result['effects'][name]
        point[name] = arr.mean()
        close(point[name], record['mean'])
        rand = np.random.default_rng(4302)
        draws = []
        for _ in range(100):
            ix = rand.integers(512, size=(50, 4, 512), dtype='i4')
            sums = np.zeros(50)
            for j, base in enumerate((0, 1, 1024, 1025)):
                sums += arr[base+2*ix[:, j]].sum(1)
            draws.append(sums/2048)
        q = np.quantile(np.concatenate(draws), [.025, .975])
        close(q, record['ci95'])
        lower[name] = q[0]

    main = secondary = 'inconclusive'
    a, b, c = 'PresentMixed-Lexical', 'PresentMixed-Shift', 'MissingMixed-Lexical'
    if point[a] < .005 or point[b] <= 0 or point[c] < -.005:
        main = 'negative'
    elif lower[a] > 0 and lower[b] > 0 and lower[c] >= -.005:
        main = 'success'
    a, b, c, d = 'PresentMixedRefusal', 'MissingMixedRefusal', 'PresentMixedGain', 'MissingMixedGain'
    if point[a] <= 0 or point[b] <= 0 or point[c] < .01 or point[d] < -.005:
        secondary = 'negative'
    elif lower[a] > 0 and lower[b] > 0 and lower[c] > 0 and lower[d] >= -.005:
        secondary = 'success'
    assert result['decision'] == main and result['secondary'] == secondary


def main(out, root):
    setup = load(out/'setup.json')
    result = load(out/'verified.json')
    assert result == load(out/'scores.json') and result['setup'] == digest(out/'setup.json')
    assert result['raw'] == digest(out/'records.npz')
    for name, sha in setup['code'].items():
        assert digest(Path(__file__).with_name(name+'.py')) == sha
    for n, name, writers in [
            (257, 'corpus', []), (258, 'dense', []), (354, 'relative', ['Split']),
            (396, 'stableforecast', ['Practice']), (411, 'pairpractice', ['Pair']),
            (425, 'indirect', [])]:
        src = root/f'exp_{n:05d}'/('001_'+name)
        assert digest(src/'verified.json') == setup['f'+str(n)]
        if n == 258:
            assert digest(src/'terminal.pt') == load(src/'verified.json')['training']['weights']
        for arm in writers:
            assert digest(src/(arm+'.pt')) == setup['weights'][arm]
    data = dict(np.load(out/'records.npz'))
    for k, sha in setup['arrays'].items():
        assert sha256(np.ascontiguousarray(data[k])).hexdigest() == sha
    read_panel(root, data)
    rebuild(data, setup)
    decision(result, *recalculate(data, result))
    print('CPU checked story sampling, 24,576 candidate lists, 4 cutoffs, 39 intervals, gates and decisions')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
