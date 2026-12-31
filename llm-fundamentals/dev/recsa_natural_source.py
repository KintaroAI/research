"""F535. Deterministic open-text windows built without any caller or model."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
import suffix_panel as original
from audit257 import digest,load
from story_corpus import canonical
from subword_recheck import corpus_matches

SHARDS = tuple(f'data{i}.json' for i in range(35,39))
N = 16385
COUNT = 128
STEPS = np.arange(N-129,N-1)
HERE = Path(__file__).resolve().parent


def refs(root,cache):
    catalog,rows,train = original.inputs(root,cache)
    excluded = {r['doc'] for r in rows}
    stamps = dict()
    for f in ('exp_00325/001_suffix','exp_00413/001_freshnames','exp_00528/001_openings'):
        archive = root/f
        cfg = load(archive/'setup.json')
        assert digest(archive/'setup.json')==load(archive/'verified.json')['setup']
        assert digest(archive/'source.json')==cfg['source']
        stamps[f] = digest(archive/'rows.json')
        assert stamps[f]==load(archive/'source.json')['rows']
        data = load(archive/'rows.json')
        for item in data if isinstance(data,list) else data['names']:
            excluded.add(item['doc'])
    prior = load(cache/'manifest.json')['shards']
    assert set(prior).isdisjoint(SHARDS)
    selected = {k:catalog[k] for k in SHARDS}
    info = dict(previous=stamps,blocked=len(excluded),training=train['sha'],
                code=digest(HERE/'recsa_natural_source.py'),earlier=prior,selected=selected)
    return info,{bytes.fromhex(key) for key in excluded},np.asarray(train['frequencies'])


def selected(stories,start,tok):
    """Find the ending document, then tokenize exactly that joined batch from scratch."""
    end = min(len(stories),start+128)
    while True:
        raw = [x[1] for x in stories[start:end]]
        encoded = tok.encode('\n\n'.join(raw),add_special_tokens=False)
        if len(encoded.ids)>=N:
            break
        assert end<len(stories)
        end = min(len(stories),end+32)
    bound = encoded.offsets[N-1][1]
    boundary = np.cumsum([len(t)+2 for t in raw])-2
    end = start+np.searchsorted(boundary,bound,side='left').item()+1
    while True:
        text = '\n\n'.join(t for _,t in stories[start:end])
        tokens = tok.encode(text,add_special_tokens=False)
        if len(tokens.ids)>=N:
            break
        assert end<len(stories)
        end += 1
    assert tok.decode(tokens.ids)==text
    return end,np.asarray(tokens.ids[:N],dtype='<u2')


def windows(out,root,cache):
    cfg,seen,freq = refs(root,cache)
    p = root/'exp_00257/001_corpus'
    with ProcessPoolExecutor(4,mp_context=get_context('spawn')) as pool:
        for batch in pool.map(original.canonicalized,cfg['earlier'].items()):
            seen.update(batch)
    cfg['deduplication'] = len(seen)
    print('Prior exclusions',len(seen),flush=True)
    rows,panels = [],[]
    tok = Tokenizer.from_file(str(p/'tokenizer.json'))
    for name,sha in cfg['selected'].items():
        bank = []
        for i,t in enumerate(original.read((name,sha))):
            if not t:
                continue
            key = canonical(t)
            if key not in seen:
                bank.append((i,t))
                seen.add(key)
            if len(bank)>=26000:
                break
        start = 0
        for _ in range(COUNT):
            end,ids = selected(bank,start,tok)
            rows.append([j for j,_ in bank[start:end]])
            panels.append(ids)
            start = end
        print('Source',name,start,'distinct documents',flush=True)
    x = np.stack(panels)
    assert x.shape==(512,N) and x.max()<10000
    train = np.memmap(p/'train.bin',mode='r',dtype='<u2')
    tests = dict(continuation=np.ascontiguousarray(x[:,-128:]),
                 caller=x[:,STEPS[:,None]+np.arange(-31,1)].reshape(-1,32).copy())
    overlap = corpus_matches(train,tests,freq)
    cfg['matches'] = {k:int(y.sum()) for k,y in overlap.items()}
    cfg['documents'] = sum(map(len,rows))
    out.mkdir(exist_ok=True,parents=True)
    with (out/'windows.npz').open('xb') as f:
        np.savez(f,ids=x,**overlap)
    cfg['windows'] = digest(out/'windows.npz')
    with (out/'source.json').open('x') as f:
        json.dump(dict(cfg,rows=rows),f,sort_keys=True)
    print('Document sources and exact overlaps',cfg['documents'],cfg['matches'],flush=True)


if __name__=='__main__':
    windows(*map(Path,sys.argv[1:]))
