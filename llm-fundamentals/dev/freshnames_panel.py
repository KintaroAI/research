"""F413. Select only previously open S42–45 name stories. Keep the scored panel disjoint."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import tokenizers
from tokenizers import Tokenizer

from audit257 import digest, load
import suffix_panel as prior
from subword_recheck import corpus_matches

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00401-subword-freshnames.json'
SHARDS = tuple(f'data{i}.json' for i in range(42, 46))
# The same exclusion-only scan as F325. These shards never supply examples.
EXCLUDE = tuple(f'data{i:02d}.json' for i in (*range(36), 49))
COUNT, FILL = 72, 24002
PINS = {
    325: ('suffix', '8a64c6b2294be982578dfdb1c6cb71fb2a4bab4b91261b2dba52bd38837b1128'),
    348: ('gap', '0b9abcd0dede19beadf3ef80247f58836729442419c48634763493b5cc19b64b'),
    358: ('actions', '97fa5f886443466dcc1d1997b13c86095ea007bb708d188868f584592736641a'),
    363: ('homographs', '45747a44d1aa00a5fdc46bfcb8429cd7a134f915b37200241a7de914635f2eda'),
    376: ('width', '18d51bb2dc0fd2c12248ef41e913508128ad30ad47e125badca3229b66718d0a'),
    386: ('confirm', '879bf2f82a379ea64bd62047551407f6908c31fbf7bf0cbc51a38d29ec3b8593'),
}


def write(path, value):
    with path.open('x') as f:
        json.dump(value, f, sort_keys=True, allow_nan=False)
        f.write('\n')


def code():
    return dict(prior.code(), freshnames_panel=digest(HERE/'freshnames_panel.py'))


def documents(x):
    if isinstance(x, list):
        for item in x:
            yield from documents(item)
    if isinstance(x, dict):
        if 'doc' in x:
            yield bytes.fromhex(x['doc'])
        for sub in x.values():
            yield from documents(sub)


def references(data):
    """Use selected document and template identities, never scores, for exclusions."""
    seen, templates, banned, queries = set(), set(), set(), set()
    for k, (method, pin) in PINS.items():
        folder = data/f'exp_{k:05d}'/('001_'+method)
        assert digest(folder/'verified.json') == pin
        assert digest(folder/'setup.json') == load(folder/'verified.json')['setup']
        cfg = load(folder/'setup.json')
        assert digest(folder/'source.json') == cfg['source']
        src = load(folder/'source.json')
        if k == 363:
            assert digest(folder/'panel.json') == cfg['panel']
            seen.update(documents(load(folder/'panel.json')))
            continue
        assert digest(folder/'rows.json') == src['rows']
        rows = load(folder/'rows.json')
        seen.update(documents(rows))
        if k in (325, 376, 386):
            assert digest(folder/'panel.npz') == src['panel']
            with np.load(folder/'panel.npz') as z:
                if k == 325:
                    templates.update(r['template'] for r in rows['names'])
                    context = z['context']
                    queries.update(map(bytes, context[:, 0, -96:]))
                    banned.update(map(bytes, context[:, :, :192].reshape(-1, 64)))
                else:
                    banned.update(map(bytes, z['fill']))
    return seen, templates, banned, queries


def collect(shards, train_path, seen, templates, previous_queries):
    rng = np.random.default_rng(4131)
    questions, background = [], []
    with ProcessPoolExecutor(max_workers=5) as pool:
        for part in pool.map(prior.canonicalized, [(k, shards[k]) for k in EXCLUDE]):
            seen.update(part)
        print('Reserved canonical hashes', len(seen), flush=True)
        sources = [(k, shards[k], train_path) for k in SHARDS]
        results = pool.map(prior.shard, sources)
        tok = Tokenizer.from_file(str(train_path/'tokenizer.json'))
        for path, names, ordinary in results:
            available = []
            for info, text in ordinary:
                doc = bytes.fromhex(info['doc'])
                if doc not in seen:
                    seen.add(doc)
                    available.append((info, text))
            filler = []
            for i in range(0, len(available), 512):
                batch = available[i:i+512]
                enc = tok.encode_batch_fast([t+'\n\nOnce' for _, t in batch], add_special_tokens=False)
                for (info, text), full in zip(batch, enc, strict=True):
                    ids = np.array(full.ids, dtype='<u2')
                    if len(ids) < 70 or tok.decode(ids[-3:]) != '\n\nOnce':
                        continue
                    filler.append((info, text, ids[:-1]))
            before = len(questions)
            for r, h, y in names:
                doc = bytes.fromhex(r['doc'])
                if doc in seen or r['template'] in templates or bytes(h[0, -96:]) in previous_queries:
                    continue
                seen.add(doc)
                templates.add(r['template'])
                previous_queries.add(bytes(h[0, -96:]))
                pad = (v for v in filler if not v[0].get('used') and len(v[2]) >= 130)
                questions.append(prior.complete_name((r, h, y), pad, tok))
            for info, text, ids in filler:
                if info.get('used'):
                    continue
                # Omit both separator tokens and a subword at each outer boundary.
                offset = int(rng.integers(1, len(ids)-66))
                background.append((dict(info, offset=offset), ids[offset:offset+64].copy()))
            print(path, 'new names', len(questions)-before, 'total filler candidates', len(background), flush=True)
    return questions, background


def choose(items, background, hits, banned):
    banned = set(banned)
    excluded = hits['query'] | hits['block'].reshape(-1, 2).any(1)
    groups = [[], [], []]
    stats = {}
    for part in SHARDS:
        eligible = [[], [], []]
        for flag, row in zip(excluded, items, strict=True):
            if not flag and row[0]['shard'] == part:
                eligible[prior.grouping(row[0])].append(row)
        sizes = list(map(len, eligible))
        n = min(32, *sizes)
        stats[part] = dict(eligible=sizes, balanced=n)
        for group, block in zip(groups, eligible, strict=True):
            group.extend(block[:n])
    print('Balanced new names', stats, list(map(len, groups)), flush=True)
    assert min(map(len, groups)) >= COUNT, 'Insufficient eligible new pairs'
    selected = [row for bucket in groups for row in bucket[:COUNT]]
    for _, text, _ in selected:
        banned.update(map(bytes, text[:, :192].reshape(-1, 64)))
    fill = []
    for (item, x), match in zip(background, hits['fill'], strict=True):
        if match or bytes(x) in banned:
            continue
        fill.append((item, x))
        banned.add(bytes(x))
        if len(fill) == FILL:
            break
    assert len(fill) == FILL, 'Insufficient fresh filler records'
    return selected, fill, stats


def build(out, data, cache):
    out.mkdir(exist_ok=True, parents=True)
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    hashes, older, train = prior.inputs(data, cache)
    f = prior.paths(data)[257]
    seen, templates, banned, previous_queries = references(data)
    seen.update(bytes.fromhex(x['doc']) for x in older)
    templates.update(x['template'] for x in older)
    selected_hashes = {k: hashes[k] for k in (*EXCLUDE, *SHARDS)}
    names, background = collect(selected_hashes, f, seen, templates, previous_queries)
    requests = dict(query=np.stack([x[0, -96:] for _, x, _ in names]),
                    block=np.concatenate([x[:, 64*(2-prior.grouping(r)):64*(3-prior.grouping(r))]
                                          for r, x, _ in names]),
                    fill=np.stack([x for _, x in background]))
    hits = corpus_matches(np.memmap(f/'train.bin', mode='r', dtype='<u2'), requests,
                          np.array(train['frequencies']))
    totals = {k: int(v.sum()) for k, v in hits.items()}
    print('Training matches', totals, flush=True)
    selected, fill, stats = choose(names, background, hits, banned)
    rows = dict(names=[r for r, _, _ in selected], fill=[r for r, _ in fill])
    docs = list(documents(rows))
    assert len(docs) == len(set(docs))
    packet = dict(context=np.stack([x for _, x, _ in selected]),
                  answers=np.stack([a for _, _, a in selected]),
                  fill=np.stack([x for _, x in fill]))
    write(out/'rows.json', rows)
    with (out/'panel.npz').open('xb') as dst:
        np.savez(dst, **packet)
    write(out/'source.json', dict(shards=selected_hashes, stats=stats, hits=totals, documents=len(docs),
                                   candidates=len(names), background=len(background),
                                   spec=digest(SPEC), code=code(), library=tokenizers.__version__,
                                   rows=digest(out/'rows.json'), panel=digest(out/'panel.npz')))
    print('Prepared', len(docs), 'distinct sources including', len(selected), 'name pairs')


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 4
    build(*map(Path, sys.argv[1:]))
