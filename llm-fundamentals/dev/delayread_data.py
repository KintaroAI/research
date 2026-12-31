"""F486. Select two disjoint open panels before computing any retrieval prices."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import json
import sys

import numpy as np
import tokenizers

from audit257 import digest, load
from story_corpus import canonical
from subword_recheck import corpus_matches
from indirect_probe import ngrams
import suffix_panel as bank
from tagtest_data import N, B, M, Q

PANELS = ('data38.json', 'data37.json')
GAPS = (0, 32, 96)
PRIOR = {'exp_00325/001_suffix': 'b197672e510ca594ab4fc95113a073a0b1270877e4bd75a57cea373592aa6662',
         'exp_00329/001_recall': '7cefabd9cad0034d8966c3c379a8995fadc3dc89691d9b01d524f76b32f9dde0'}
F476 = '45b65300023bcb5b6e85055cc36f2e58f7f423211e03a694586620f51c7446a0'
eq = np.testing.assert_array_equal


def excluded(root, cache):
    hashes, rows, corpus = bank.inputs(root, cache)
    names = {k: v for k, v in hashes.items() if k != 'data01.json'}
    assert set(names) == {f'data{k:02d}.json' for k in range(50) if k != 1}
    rows = list(rows)
    for key, value in PRIOR.items():
        path = root/key/'rows.json'
        assert digest(path) == value
        group = load(path)
        if isinstance(group, dict):
            group = group['text']+group['names']
        rows.extend(group)
    docs = {bytes.fromhex(r['doc']) for r in rows}
    docs.update(bytes.fromhex(r['filler']['doc']) for r in rows if r.get('filler'))
    prior = root/'exp_00476/001_tagtest'
    assert digest(prior/'verified.json') == F476
    assert digest(prior/'records.npz') == load(prior/'verified.json')['raw']
    with np.load(prior/'records.npz') as z:
        questions = set(map(bytes, z['text'][:, 64:96]))
    return names, docs, questions, np.array(corpus['frequencies'])


def pool():
    return ProcessPoolExecutor(max_workers=4, mp_context=get_context('fork'))


def windows(x, gap):
    ids = np.r_[0:64, 64+gap:128+gap]
    return x[:, ids]


def encode(job):
    corpus, text = job
    tok = tokenizers.Tokenizer.from_file(str(corpus/'tokenizer.json'))
    pieces = [bytes.fromhex(x) for x in load(corpus/'pieces.json')]
    rows = tok.encode_batch_fast(text, add_special_tokens=False)
    result = []
    for raw, row in zip(text, rows, strict=True):
        ids = row.ids
        assert tok.decode(ids) == raw
        assert b''.join(pieces[j] for j in ids) == raw.encode()
        result.append(np.array(ids, '<u2'))
    return result


def reserve(stories, corpus, seed):
    rng = np.random.default_rng(seed)
    long, short, collisions = [], [], 0
    chunk = 2048
    jobs = [(corpus, [v for _, v in stories[j:j+chunk]]) for j in range(0, len(stories), chunk)]
    with pool() as workers:
        for j, group in enumerate(workers.map(encode, jobs)):
            for i, row in enumerate(group):
                pos = stories[j*chunk+i][0]
                length = len(row)
                if 64 <= length < 128:
                    short.append((pos, length, 0, row[:64].copy()))
                if length < 224:
                    continue
                start = int(rng.integers(length-223))
                sample = row[start:start+224].copy()
                own = ngrams(sample[:64], 4)
                if any(own & ngrams(sample[64+g:96+g], 4) for g in GAPS):
                    collisions += 1
                else:
                    long.append((pos, length, start, sample))
    candidates = ([long[i] for i in rng.permutation(len(long))[:4096]],
                  [short[i] for i in rng.permutation(len(short))[:1536]])
    return candidates, dict(long=len(long), short=len(short), overlap=collisions)


def training(data, a, panels, freq):
    requests = {}
    for p, pair in enumerate(panels):
        for name, items in zip(['Targets', 'Distractors'], pair, strict=True):
            key = str(p)+name
            seq = a[key] = np.stack([item[-1] for item in items])
            a[key+'Meta'] = np.array([item[:3] for item in items], 'i8')
            requests[key] = seq[:, :64].copy()
            if name == 'Targets':
                requests[key+'Rest'] = seq[:, 64:].reshape(-1, 32).copy()
    train = np.memmap(data/'train.bin', 'u2', 'r')
    for k, value in corpus_matches(train, requests, freq).items():
        a[k+'Hit'] = value.reshape(-1, 5) if k.endswith('Rest') else value


class Unique:
    def __init__(self, past):
        self.observed, self.sources, self.left, self.right = past, set(), set(), set()

    def accept(self, item):
        source = item[:64].tobytes()
        if source in self.sources:
            return False
        obs = [item[64+g:96+g] for g in GAPS] if len(item) > 64 else []
        seen = set(map(bytes, obs))
        if len(seen) != len(obs) or seen & self.observed:
            return False
        left = ngrams(item[:64], 16)
        right = set().union(*(ngrams(o, 16) for o in obs))
        if left & right or left & self.right or right & self.left:
            return False
        self.observed.update(seen)
        self.sources.add(source)
        self.left.update(left)
        self.right.update(right)
        return True


def select(a, p, valid):
    chosen, metadata, review = [], [], {}
    for role, size in [('Targets', N), ('Distractors', M-N)]:
        key = p+role
        skip = a[key+'Hit'].copy()
        if role == 'Targets':
            skip |= a[key+'RestHit'].any(1)
        ids = []
        rejects = 0
        for i in np.flatnonzero(~skip):
            if not valid.accept(a[key][i]):
                rejects += 1
                continue
            ids.append(i)
            if len(ids) == size:
                break
        review[role] = dict(reserved=len(skip), train=int(skip.sum()), skip=rejects, kept=len(ids))
        print(p, role, review[role], flush=True)
        assert len(ids) == size, 'Insufficient eligible records'
        a[key+'Chosen'] = np.array(ids)
        chosen.append(a[key][ids])
        metadata.append(a[key+'Meta'][ids])
    return chosen[0], np.vstack([x[:, :64] for x in chosen]), np.vstack(metadata), review


def arrange(seed, seq, source, metadata):
    rng = np.random.default_rng(seed)
    loc = np.empty(M, dtype='i8')
    age = np.empty(M, dtype='u1')
    for j in range(4):
        i = np.arange(Q)+j*Q
        k = np.arange(B-Q)+N+j*(B-Q)
        loc[np.r_[i, k]] = j*B+rng.permutation(B)
        age[loc[i]] = i % 6
        age[np.sort(loc[k])] = np.arange(B-Q) % 6
    eq(np.sort(loc), np.arange(M))
    order = np.argsort(loc)
    eq(source[order][loc[:N]], seq[:, :64])
    eq(loc[:N]//B, np.arange(N)//Q)
    return dict(story=metadata[order], loc=loc[:N].copy(), age=age, window=seq, source=source[order])


def prepare(root, cache):
    names, seen, earlier, freq = excluded(root, cache)
    corpus = root/'exp_00257/001_corpus'
    cfg = dict(shards=names, prior=len(seen), old=len(earlier), tokenizer=tokenizers.__version__)
    prior = len(seen)
    with pool() as workers:
        jobs = [(name, sha) for name, sha in names.items() if name not in PANELS]
        for group in workers.map(bank.canonicalized, jobs):
            seen.update(group)
    print('Canonical exclusions', len(seen), 'including', prior, 'prior records', flush=True)
    cfg['excluded'] = len(seen)
    panels, a = [], {}
    for j, name in enumerate(PANELS):
        rows = bank.read((name, names[name]))
        usable = []
        for i, raw in enumerate(rows):
            fp = canonical(raw)
            if raw and fp not in seen:
                usable.append((i, raw))
                seen.add(fp)
        selected, meta = reserve(usable, corpus, 4861+j)
        meta.update(size=len(rows), usable=len(usable))
        cfg[str(j)] = meta
        print(name, meta, flush=True)
        panels.append(selected)
    training(corpus, a, panels, freq)
    allow = Unique(earlier)
    for j in range(2):
        p = str(j)
        x, src, record, review = select(a, p, allow)
        cfg[p].update(review)
        data = arrange(4863+j, x, src, record)
        a.update({p+k: v for k, v in data.items()})
    return cfg, a


def main(mode, cache, out, root):
    out.mkdir(exist_ok=True, parents=True)
    cfg, a = prepare(root, cache)
    target = out/'selection.npz'
    if mode == 'verify':
        with np.load(target) as z:
            assert set(a) == set(z)
            for k, value in a.items():
                eq(z[k], value, strict=True)
    else:
        with target.open('xb') as f:
            np.savez(f, **a)
    cfg.update(raw=digest(target), code=digest(Path(__file__)))
    path = out/'sources.json'
    if mode == 'verify':
        assert cfg == load(path)
    else:
        path.write_text(json.dumps(cfg, sort_keys=True, allow_nan=False)+'\n')


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('reserve', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
