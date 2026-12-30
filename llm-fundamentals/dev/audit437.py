"""F437. Rebuild byte boundaries, story choices, scores and trajectories on CPU."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from audit257 import digest, load
import audit430 as bank
import audit436 as judge


eq = np.testing.assert_array_equal


def rebuild_panel(root, a):
    corpus = root/'exp_00257/001_corpus'
    words = [bytes.fromhex(piece) for piece in load(corpus/'pieces.json')]
    letters = np.array([any(bytes([c]).isalpha() for c in w) for w in words])
    eq(letters, a['letters'])
    ids = np.memmap(corpus/'report.bin', mode='r', dtype='<u2')
    offsets = np.r_[0, np.cumsum(np.array([len(x) for x in words])[ids])]
    raw = b''.join(words[t] for t in ids)
    closed = np.zeros(len(ids), bool)
    pos = raw.find(b'\n\n')
    while pos >= 0:
        lo, hi = np.searchsorted(offsets, [pos, pos+1], side='right')
        closed[lo-1:hi] = True
        pos = raw.find(b'\n\n', pos+1)
    with np.load(root/'exp_00425/001_indirect/records.npz') as z:
        extended = set(z['loc'])
    blocked = np.zeros(len(ids), bool)
    for j in range(2048):
        start = 768*j
        blocked[start:start+(128 if j in extended else 64)] = True
    chunks = np.flatnonzero(~closed)
    small, allowed = [], []
    rng = np.random.default_rng(4301)
    for run in np.split(chunks, np.flatnonzero(np.diff(chunks) > 1)+1):
        if len(run) < 64 or blocked[run].any():
            continue
        if len(run) < 128:
            small.append(run[0])
            continue
        start = run[0]+rng.integers(len(run)-127)
        source = {ids[i:i+4].tobytes() for i in range(start, start+61)}
        if not any(ids[i:i+4].tobytes() in source for i in range(start+64, start+93)):
            allowed.append(start)
    assert len(allowed) == 5696 and len(small) == 604
    deny = {ids[p:p+16].tobytes() for i in allowed for p in range(i, i+49)}
    valid = []
    for i in allowed:
        if not any(ids[p:p+16].tobytes() in deny for p in range(i+64, i+81)):
            valid.append(i)
    assert len(valid) == 5690
    rng.shuffle(valid)
    with np.load(root/'exp_00430/001_trust/records.npz') as z:
        eq(valid[:4096], z['starts'])
    keep = valid[4096:5632]
    qtext = np.stack([ids[p:p+128] for p in keep])
    eq(qtext, a['text'])
    eq(a['absent'], [~np.isin(row[96:], row[:64]) for row in qtext])
    seen = {row[:64].tobytes() for row in qtext}
    questions = {row[j:j+16].tobytes() for row in qtext for j in range(64, 81)}
    choices = []
    for start in small:
        row = ids[start:start+64]
        if row.tobytes() in seen or any(row[j:j+16].tobytes() in questions for j in range(49)):
            continue
        seen.add(row.tobytes())
        choices.append(start)
    assert len(choices) == a['available'].item()
    rng = np.random.default_rng(4371)
    more = [choices[j] for j in rng.choice(len(choices), size=512, replace=False)]
    repacked = []
    for ix in (0, 1):
        flat = keep[ix*768:ix*768+768]+more[256*ix:256*ix+256]
        blocks = np.array(flat).reshape(-1, 2)
        rng.shuffle(blocks)
        repacked.extend(blocks.ravel())
    eq(repacked, a['starts'])
    table = {p: j for j, p in enumerate(repacked)}
    assert len(table) == 2048
    loc = np.array([table[start] for start in keep])
    eq(loc, a['loc'])
    eq(loc % 2, np.arange(1536) % 2)
    eq(a['source'], np.stack([ids[p:p+64] for p in repacked]))
    assert np.unique(a['source'], axis=0).shape == (2048, 64)
    assert np.all(a['absent'].reshape(2, -1).sum(1) >= 12000)


def rebuild_lists(a, setup):
    assert a['wire'].shape == (2048, 1024)
    q = bank.unit(a['query'])
    k = bank.unit(a['keys'])
    for case in range(2):
        ix = slice(768*case, 768*case+768)
        for source in (case, 1-case):
            offset = 1024*source
            memory = slice(offset, offset+1024)
            scope = 'Present' if source == case else 'Missing'
            lex = bank.first(bank.lexical(a['text'][ix, 64:96], a['archive'][memory],
                                          a['letters'])[:768])+offset
            learned = bank.first(q[ix]@k[memory].T)+offset
            rows = [list(dict.fromkeys([*x[:6], *y]))[:8] for x, y in zip(lex, learned)]
            for tag, lst in [('Lexical', lex), ('Learned', learned), ('Mixed', rows)]:
                eq(a[scope+tag+'List'][ix], lst)
            if source != case:
                continue
            for age in (0, 1):
                dates = np.arange(offset+age, offset+1024, 2)
                pick = np.arange(ix.start+age, ix.stop, 2)
                truth = a['loc'][pick]
                g = setup['groups'][2*case+age]
                assert (case, age) == (g['bank'], g['date'])
                for field, records in [('full', dates), ('eligible', truth)]:
                    good = np.all(a['source'][records] == a['archive'][records], axis=1)
                    assert g[field] == good.sum() and good.mean() >= .85
                assert g['absent'] == a['absent'][pick].sum()
                for tag, minimum in [('Lexical', .40), ('Learned', .10), ('Mixed', 0.)]:
                    lst = a['Present'+tag+'List'][pick]
                    right = lst == truth[:, None]
                    shift = lst == (offset+(truth+1) % 1024)[:, None]
                    assert g[tag] == right.sum() and right.sum() >= 384*minimum
                    assert g[tag+'Damaged'] == shift.sum()
                    if minimum:
                        assert shift.sum() < 384*.05
                for tag in ('Located', 'Recent', 'Wrong'):
                    judge.near(g[tag], judge.costs(a[tag][pick]).mean())
                assert g['Located']+.10 <= g['Recent'] and g['Located']+.20 <= g['Wrong']


def main(out, root):
    setup = load(out/'setup.json')
    r = load(out/'verified.json')
    assert r == load(out/'scores.json') and digest(out/'setup.json') == r['setup']
    assert digest(out/'records.npz') == r['raw']
    for name, checksum in setup['code'].items():
        assert digest(Path(__file__).with_name(name+'.py')) == checksum
    for number, folder, models in [(257, 'corpus', []), (258, 'dense', []), (354, 'relative', ['Split']),
                                   (396, 'stableforecast', ['Practice']), (411, 'pairpractice', ['Pair']),
                                   (425, 'indirect', []), (430, 'trust', []), (436, 'backoff', [])]:
        path = root/f'exp_{number:05d}'/('001_'+folder)
        assert digest(path/'verified.json') == setup['f'+str(number)]
        if number == 258:
            assert digest(path/'terminal.pt') == load(path/'verified.json')['training']['weights']
        for model in models:
            assert digest(path/(model+'.pt')) == setup['weights'][model]
    assert setup['cutoffs'] == r['cutoffs'] == load(root/'exp_00436/001_backoff/verified.json')['cutoffs']
    a = dict(np.load(out/'records.npz'))
    for name, value in setup['inputs'].items():
        assert sha256(np.ascontiguousarray(a[name])).hexdigest() == value
    rebuild_panel(root, a)
    rebuild_lists(a, setup)
    gains = {}
    recent = judge.costs(a['Recent'])
    with np.load(root/'exp_00430/001_trust/records.npz') as z:
        for idx in ('Lexical', 'Mixed'):
            observed = judge.gap(z, 'Cal'+idx)
            th = [np.sort(observed)[-rank] for rank in (103, 21)]
            judge.near(th, [r['cutoffs'][idx][k] for k in ('Hard', 'Strict')])
            judge.check_views(a, r, a, recent, idx, th, gains)
    judge.decide(r, gains, 4372)
    print('CPU checked 1,536 stories, 512 distractors, 6,144 scored lists,',
          'all trajectories, 38 intervals and three decisions')


if __name__ == '__main__':
    assert __debug__
    main(*map(Path, sys.argv[1:]))
