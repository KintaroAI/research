"""F486. Check the selected stories, training scans, stored positions and all lists."""
import numpy as np
from tokenizers import Tokenizer

from audit257 import digest, load
from audit311 import overlap
from audit430 import first
from audit436 import costs, near
from audit476 import normalized, phrases, BASE
from audit325 import canonical, prior_rows
from delayread_data import PRIOR

eq = np.testing.assert_array_equal
N, M = 3072, 4096
Q = np.arange(N)


def panels(out, root, a, prep):
    cfg = load(out/'sources.json')
    assert digest(out/'sources.json') == prep['selection']
    assert digest(out/'selection.npz') == cfg['raw']
    assert len(cfg['shards']) == 49 and 'data01.json' not in cfg['shards']
    corpus = root/'exp_00257/001_corpus'
    tokenizer = Tokenizer.from_file(str(corpus/'tokenizer.json'))
    documents, prior, prior_ids = set(), set(), set()
    earlier = root/'exp_00476/001_tagtest'
    with np.load(earlier/'records.npz') as z:
        prior_ids.update(map(bytes, z['text'][:, 64:96]))
        for j in '01':
            eq(a[j+'letters'], z['letters'])
            eq(a[j+'df'], z['df'])
    for doc in prior_rows(root):
        prior.add(doc['doc'])
    for folder, stamp in PRIOR.items():
        f = root/folder/'rows.json'
        assert digest(f) == stamp
        selection = load(f)
        if isinstance(selection, dict):
            selection = selection['names']+selection['text']
        for doc in selection:
            prior.add(doc['doc'])
            if doc.get('filler'):
                prior.add(doc['filler']['doc'])
    assert len(prior) == cfg['prior']
    records, left, right = set(), set(), set()
    with np.load(out/'selection.npz') as chosen:
        for p, shard in enumerate(('data38.json', 'data37.json')):
            assert digest(BASE/shard) == cfg['shards'][shard]
            raw = load(BASE/shard)
            j = str(p)
            rows = a[j+'story']
            assert len(rows) == len(set(rows[:, 0])) == M
            active = {int(x): i for i, x in enumerate(a[j+'loc'])}
            assert len(active) == N
            for field in ('window', 'story', 'loc', 'source', 'age'):
                eq(a[j+field], chosen[j+field])
            for pos, (idx, length, offset) in enumerate(rows):
                text = raw[idx]['story'].strip()
                assert normalized(text) and canonical(text) not in prior
                assert normalized(text) not in documents
                documents.add(normalized(text))
                ids = tokenizer.encode(text, add_special_tokens=False).ids
                assert len(ids) == length and tokenizer.decode(ids) == text
                record = ids[offset:offset+64]
                assert len(record) == 64 and tuple(record) not in records
                records.add(tuple(record))
                left.update(phrases(record, 16))
                eq(record, a[j+'source'][pos])
                if pos not in active:
                    assert offset == 0 and 64 <= length < 128
                    continue
                i = active[pos]
                sequence = ids[offset:offset+224]
                assert len(sequence) == 224
                eq(sequence, a[j+'window'][i])
                for g in (0, 32, 96):
                    x = a[j+'G'+str(g)+'_text'][i]
                    eq(x, record+sequence[g+64:g+128])
                    query = x[64:96]
                    assert bytes(query) not in prior_ids
                    prior_ids.add(bytes(query))
                    assert phrases(record, 4).isdisjoint(phrases(query, 4))
                    right.update(phrases(query, 16))
    assert left.isdisjoint(right)
    print('Selected story IDs and question isolation verified', flush=True)
    for name, fingerprint in cfg['shards'].items():
        if name in ('data38.json', 'data37.json'):
            continue
        assert digest(BASE/name) == fingerprint
        assert all(normalized(doc['story']) not in documents for doc in load(BASE/name))
    print('Open shard exclusions verified', flush=True)
    train = np.memmap(corpus/'train.bin', dtype='<u2', mode='r')
    for k, width, start in [('source', 64, 0), ('window', 32, 64)]:
        pool = np.vstack([a[j+k][:, start:].reshape(-1, width) for j in '01'])
        assert not overlap(train, np.ascontiguousarray(pool)).any()
    print('Full training stream exclusions verified', flush=True)


def layout(a, s, p):
    seed = np.random.default_rng(4863+int(p))
    good = (a['archive'] == a['source']).all(1)
    index = []
    eq(a['vocab'][a['labels'][0]], a['archive'])
    eq(a['vocab'][a['labels'][1]], a['source'])
    for j, group in enumerate(s['controls'][p]):
        base = 1024*j
        src = a['source'][base:base+1024]
        lookup = {}
        for r, ids in enumerate(src.tolist()):
            top = sorted({z for z in ids if a['letters'][z]}, key=lambda z: (a['df'][z], z))[:8]
            eq(a['Rare8Tags'][base+r], top+[65535]*(8-len(top)))
            for z in top:
                lookup.setdefault(z, []).append(r)
        index.append(lookup)
        perm = seed.permutation(1024)+base
        ids = Q[Q//768 == j]
        eq(a['loc'][ids], perm[:768])
        eq(a['age'][perm[:768]], ids % 6)
        eq(a['age'][np.sort(perm[768:])], np.arange(256) % 6)
        assert group['full'] == good[perm].sum()
        target = perm[:768]
        assert group['eligible'] == good[target].sum()
        eq(group['dates'], good[target].reshape(-1, 6).sum(0))
        for name in ('Recent', 'Direct', 'Displaced'):
            near(group[name.lower()], costs(a['Ref'+name][ids]).mean())
        slots = a['RefPresentList'][ids]
        assert (slots == target[:, None]).sum() == group['offered']
        assert (slots == (base+(target+1) % 1024)[:, None]).sum() == group['shifted']
    return index


def ranking(a, b, index):
    weights = np.log(65537/(a['df'].astype('f8')+1))
    for j in range(4):
        group = Q[Q//768 == j]
        observed = [sorted(set(x)) for x in b['text'][group, 64:96].tolist()]
        for k in ('Present', 'Missing'):
            bank = j ^ int(k == 'Missing')
            lookup = index[bank]
            values = np.zeros((768, 1024))
            for row, ids in enumerate(observed):
                for token in ids:
                    if token in lookup:
                        values[row, lookup[token]] += weights[token]
            slots = first(values)+1024*bank
            eq(slots, b[k+'List'][group])
            if k == 'Present':
                for pos, target in enumerate(a['loc'][group]):
                    if target not in slots[pos]:
                        slots[pos, -1] = target
                eq(slots, b['InjectList'][group])
