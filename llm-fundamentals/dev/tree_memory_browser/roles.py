"""Build an offline F377/F378 role-reversal guide from verified choices."""
from pathlib import Path
import sys

import numpy as np

from site_core import checked, experiment, layout, read, require

HERE = Path(__file__).resolve().parent
F377 = '654d287352e9e18e9e0ba9df20395c787e632d9e34a66721818455fc17384925'
F378 = '6b313bc17d20baac31a7c650ba0fb56fe757efc7dbb00f0fce5330957cc317d5'
VERBS = [('gave', 'received'), ('sold', 'bought'), ('lent', 'borrowed'), ('charged', 'paid')]
OBJECTS = ['ball', 'book', 'toy', 'bike']
eq = np.testing.assert_array_equal


def archive(folder, report, name):
    path = checked(folder / (name + '.npz'), report['raw'][name])
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


def pilot(choices, heads, results):
    # The partner order is shuffled. Restore its original order before swapping roles.
    hits = {}
    for method in ('Directed', 'Displaced'):
        a = heads[method + '-pilot'].astype(float).reshape(8, 2, 256, 32)
        a /= np.linalg.norm(a, axis=-1, keepdims=True)
        pairs = a[np.arange(8)[:, None], 1, choices['match']]
        margin = (a[:, 0] * (pairs - pairs[:, np.arange(256) ^ 1])).sum(-1)
        right = margin > 0
        require(np.min(abs(margin)) > 1e-9, 'Unexpected pilot tie')
        eq(right.mean(), results[method]['rate'])
        eq(right.reshape(-1, 2).all(1).mean(), results[method]['paired'])
        hits[method] = int(right.sum())
    return hits


def review(name, method, texts, results, scores, stored):
    q, y = texts['q'], texts['y']
    require(np.isfinite(scores).all() and scores.shape == (len(q), 2), 'Missing score')
    diff = scores[:, 1] - scores[:, 0]
    tied = abs(diff) <= 1e-9
    right = np.where(tied, .5, (diff > 0) == y)
    eq(right, stored)
    summary = results['views'][name][method]['eligible']
    paired = lambda h: (h.reshape(-1, 2) == 1).all(1).mean()
    eq(right.size, summary['n'])
    eq(right.mean(), summary['total' if method == 'LM' else 'rate'])
    eq(int(tied.sum()), summary['ties'])
    eq(paired(right), summary['paired' if method == 'LM' else 'strict'])
    if name != 'One':
        for inv in (0, 1):
            sub = right[texts['inverse'] == inv]
            eq(sub.mean(), summary['direction'][inv])
            if method != 'LM':
                eq(paired(sub), summary['paired'][inv])
    return np.where(tied, 2, diff > 0).tolist()


def check_story(name, panel, text, pairs):
    # Re-read all English sentences to ensure that every control maps to the intended roles.
    n = len(panel['q'])
    eq(n, {'One': 256, 'Two': 3072, 'Charge': 1024}[name])
    eq(panel['r'][::2], panel['r'][1::2])
    eq(panel['y'][::2], 1 - panel['y'][1::2])
    if name != 'One':
        opts = panel['ids'][panel['r']]
        eq(np.sort(opts[:, 0]), np.sort(opts[:, 1]))
    for i in range(n):
        b = i // (8 if name == 'One' else 32)
        source = i % 2
        x, y = pairs[b % 8]
        noun = OBJECTS[b // 8 % 4]
        vf = VERBS[3 if name == 'Charge' else b // 32]
        def sentence(form, front, person, article):
            first, last = (x, y) if form == person else (y, x)
            obj = f'{article} {noun}'
            if name == 'One':
                line = f'{first} carried {obj} to school'
            elif name == 'Two':
                prep = 'from' if form else 'to'
                line = f'{first} {vf[form]} {obj} {prep} {last}'
            else:
                line = f'{first} {vf[form]} {last} for {obj}'
            return 'Today ' + line + '.' if front else line + ' today.'
        qform, rform = (0, 0) if name == 'One' else (i >> 4 & 1, i >> 3 & 1)
        eq(qform != rform, panel['inverse'][i])
        eq(text[panel['q'][i]], sentence(qform, i & 4, source, 'a'))
        correct = panel['y'][i]
        for slot, opt in enumerate(panel['r'][i]):
            eq(text[opt], sentence(rform, i & 2, source ^ (slot != correct), 'the'))


def build(root):
    src, old, c = experiment(root, 377, 'handoff', F377)
    dst, new, d = experiment(root, 378, 'seller', F378)
    require(c['f257'] == d['f257'] and d['f377'] == F377, 'Unexpected source')
    tok, _, meta = experiment(root, 257, 'corpus', c['f257'])
    vocab = read(checked(tok / 'pieces.json', meta['artifacts']['pieces.json']))
    def decode(ids):
        return b''.join(bytes.fromhex(vocab[i]) for i in ids).decode().strip()
    def f377(k):
        return archive(src, old, k)
    def f378(k):
        return archive(dst, new, k)
    hits = pilot(f378('pilot'), f378('heads'), new['pilots'])
    panels, pairs, messages = {}, None, set()
    for name in ('One', 'Two', 'Charge'):
        data, scores = f378(name), f378(name + '-scores')
        decoded = f378(name + '-frozen')['read']
        eq(decoded, data['ids'])
        require(scores['keep'].all() and decoded.shape[1] == 8, 'Failed readback')
        names = [[decode([j]) for j in pair] for pair in data['names']]
        if pairs is None:
            pairs = names
        eq(names, pairs)
        text = list(map(decode, decoded))
        messages.update(text)
        check_story(name, data, text, pairs)
        picks = {m: review(name, m, data, new, scores[m + '-scores'], scores[m + '-hit'])
                 for m in ('Directed', 'Displaced', 'F375', 'Content', 'Raw', 'Initial',
                           'Mention', 'Preposition', 'Script')}
        if name != 'Charge':
            other = f377(name + '-texts')
            for k, v in other.items():
                eq(v, data[k])
            eq(decoded, f377(name + '-packets')['read'])
            a = f377(name + '-choices')
            require(a['keep'].all(), 'Missing F377 choice')
            eq(a['Matched-hit'], scores['F375-hit'])
            eq(a['LM-score'], -a['bits'].sum(-1))
            picks['LM'] = review(name, 'LM', data, old, a['LM-score'], a['LM-hit'])
        records = np.column_stack((data['q'], data['r'], data['y']))
        panels[name] = dict(text=text, trials=records.tolist(), picks=picks)
    require(len(messages) == 2304, 'Missing or duplicated sentences')
    return dict(panels=panels, names=pairs, objects=OBJECTS, verbs=VERBS, pilot=hits)


if __name__ == '__main__':
    data = build(Path(sys.argv[1]))
    html = layout('Who gave what?', 'F377 and F378 · Roles',
                  (HERE / 'roles.html').read_text(), data, (HERE / 'roles.js').read_text())
    Path(sys.argv[2]).write_text(html, encoding='utf-8')
