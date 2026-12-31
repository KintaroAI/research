"""F535. Independently reconstruct open window membership, disjointness and overlap flags."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
import json
import numpy as np
from tokenizers import Tokenizer

from audit257 import digest,load
from story_corpus import BASE

eq = np.testing.assert_array_equal


def docs(pair):
    name,expected = pair
    b = (BASE/name).read_bytes()
    assert sha256(b).hexdigest()==expected
    return [row['story'].strip() for row in json.loads(b)]


def key(text):
    return sha256(' '.join(text.casefold().split()).encode('utf-8')).hexdigest()


def taken(pair):
    return set(map(key,docs(pair)))


def previous(root):
    old = set()
    for path in ('exp_00228/001_scatter','exp_00235/001_deep','exp_00242/001_transfer'):
        setup = load(root/path/'setup.json')
        old.update(r['doc'] for k in ('rows','pilot') for r in setup[k])
    for path in ('exp_00325/001_suffix','exp_00413/001_freshnames','exp_00528/001_openings'):
        rows = load(root/path/'rows.json')
        old.update(r['doc'] for r in (rows if type(rows)==list else rows['names']))
    return old


def windows(out,root,cache):
    source = load(out/'source.json')
    assert source['windows']==digest(out/'windows.npz')
    frames = np.load(out/'windows.npz')['ids']
    assert frames.shape==(512,16385) and frames.dtype==np.uint16
    earlier = load(cache/'manifest.json')['shards']
    assert earlier==source['earlier']
    assert set(source['selected'])=={f'data{i}.json' for i in (35,36,37,38)}
    assert set(earlier).isdisjoint(source['selected'])
    avoid = previous(root)
    assert len(avoid)==source['blocked']
    with ProcessPoolExecutor(4,mp_context=get_context('spawn')) as pool:
        for banned in pool.map(taken,earlier.items()):
            avoid.update(banned)
    assert len(avoid)==source['deduplication']
    tok = Tokenizer.from_file(str(root/'exp_00257/001_corpus/tokenizer.json'))
    assert len(source['rows'])==512 and sum(map(len,source['rows']))==source['documents']
    for shard,pair in enumerate(sorted(source['selected'].items())):
        stories = docs(pair)
        selected = []
        for i,t in enumerate(stories):
            h = key(t)
            if t and h not in avoid:
                selected.append(i)
                avoid.add(h)
            if len(selected)==26000:
                break
        cursor = 0
        for i in range(128*shard,128*shard+128):
            ids = source['rows'][i]
            end = cursor+len(ids)
            assert ids==selected[cursor:end] and end>cursor
            cursor = end
            text = '\n\n'.join(stories[j] for j in ids)
            encoded = tok.encode(text,add_special_tokens=False)
            eq(encoded.ids[:16385],frames[i])
            assert encoded.offsets[16384][1]>len(text)-len(stories[ids[-1]])-2
        print('Rebuilt',pair[0],cursor,flush=True)


def overlap(out,root):
    """Use exact byte matches behind independently chosen 4-token anchor positions."""
    with np.load(out/'windows.npz') as raw:
        x = raw['ids']
        caller = np.lib.stride_tricks.sliding_window_view(x[:,16225:-1],32,axis=1)
        queries = dict(caller=caller.reshape(-1,32).copy(),continuation=x[:,-128:].copy())
        expected = {k:raw[k] for k in queries}
    p = root/'exp_00257/001_corpus/train.bin'
    assert digest(p)==load(out/'source.json')['training']
    train = np.memmap(p,dtype='<u2',mode='r')
    # Sort of 64k anchors would otherwise make the corpus pass prohibitively slow.
    # Index exact four-ID anchors by a 21-bit filter. Recheck every candidate byte.
    freq = np.bincount(train,minlength=10000)
    lookup = {}
    def bucket(a):
        return ((a*np.uint64(0x9e3779b97f4a7c15))>>43)
    for k,y in queries.items():
        assert len(y)==len(expected[k])
        tiles = y.reshape(len(y),-1,4)
        offsets = freq[tiles].sum(2).argmin(1)
        anchors = y.view('<u8')[np.arange(len(y)),offsets]
        for j,code in enumerate(anchors):
            lookup.setdefault(code,[]).append((k,j,int(offsets[j])*4))
    have = {k:np.zeros(len(y),bool) for k,y in queries.items()}
    occupied = np.zeros(2**21,bool)
    occupied[bucket(np.array(list(lookup),dtype='<u8'))] = True
    allcodes = np.lib.stride_tricks.sliding_window_view(train,4).view('<u8')[:,0]
    for first in range(0,len(allcodes),1<<20):
        chunk = allcodes[first:first+(1<<20)]
        for j in np.flatnonzero(occupied[bucket(chunk)]):
            for k,idx,off in lookup.get(chunk[j],()):
                start = first+j-off
                if start>=0 and not have[k][idx]:
                    q = queries[k][idx]
                    if q.tobytes()==train[start:start+len(q)].tobytes():
                        have[k][idx] = True
    for k,y in expected.items():
        eq(have[k],y)
