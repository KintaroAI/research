"""F112. A sealed, position-recorded confirmation sample from Gutenberg and data06."""
import json
from pathlib import Path
import sys

import numpy as np

from absence_text import history
from tree_text import BOOK, SWAP, WIDTH, mt, windows

DATA06 = 'b24dcde7800102bebab6186f41cb38e25da7959ca9b0a639670639441e5ab0b8'
F109 = '15e882329f6177aaa085458c51a1047284280d72ef2c3c25f4cd1fe704b0fcdd'
N, SEED = 1024, 2944


def reject(seen, row, paired):
    """No shared 48-character window, even between the two rendered spellings."""
    assert len(row) == WIDTH
    pieces = set(windows(row,48))
    if len(pieces) != WIDTH-47:
        return 'within'
    if paired:
        other = {p.translate(SWAP) for p in pieces}
        if not other.isdisjoint(pieces):
            return 'pair'
        pieces.update(other)
    if not seen.isdisjoint(pieces):
        return 'history_or_selected'
    seen.update(pieces)
    return None


def previous(tree,fixed,mixed,base):
    seen, probes = history(tree,fixed,mixed)
    seen.update(windows(mt.normalize(mt.read('S').decode()),48))
    assert mt.digest((base/'data.json').read_bytes()) == F109
    expected = json.loads((base/'data.json').read_text())['hashes']
    with np.load(base/'data.npz') as data:
        for name in ('train','test'):
            blob = data[name].tobytes()
            assert mt.digest(blob) == expected[name]
            seen.update(windows(blob,48))
        np.testing.assert_array_equal(data['test'][:2560],probes)
    return seen


def sample(tree,fixed,mixed,base):
    seen = previous(tree,fixed,mixed,base)
    rng = np.random.default_rng(SEED)
    offsets = {k:[] for k in 'SGH'}
    texts = {k:[] for k in 'SGH'}
    drops = {k:dict(within=0,pair=0,history_or_selected=0) for k in 'SGH'}

    def add(key, row, offset):
        reason = reject(seen,row,key != 'H')
        if reason:
            drops[key][reason] += 1
            return
        offsets[key].append(offset)
        texts[key].append(row)

    raw = (tree/'pg100.txt').read_bytes()
    assert mt.digest(raw) == BOOK
    body = raw.decode().split('From fairest creatures',1)[1].split('*** END OF THE PROJECT',1)[0]
    book = mt.normalize('From fairest creatures'+body)
    for start in (WIDTH*rng.permutation(len(book)//WIDTH)).tolist():
        add('S',book[start:start+WIDTH],start)
        if len(texts['S']) == N:
            break

    shard = mt.FILES['data03'][0].with_name('data06.json').read_bytes()
    assert mt.digest(shard) == DATA06
    records = json.loads(shard)
    tag = {v:k for k,v in mt.TAGS.items()}
    for pos in rng.permutation(len(records)).tolist():
        entry = records[pos]
        key = tag.get(entry['source'])
        if key is None or len(texts[key]) >= N:
            continue
        story = mt.normalize(entry['story'])
        if len(story) >= WIDTH:
            start = int(rng.integers(len(story)-WIDTH+1))
            add(key,story[start:start+WIDTH],[pos,start])
        if len(texts['G']) == len(texts['H']) == N:
            break
    assert all(len(rows)==N for rows in texts.values())
    s,g,h = (b''.join(texts[k]) for k in 'SGH')
    rows = np.frombuffer(s+s.translate(SWAP)+g+g.translate(SWAP)+h,np.uint8).reshape(5*N,WIDTH)
    info = dict(seed=SEED,book=BOOK,shard=DATA06,sources=offsets,rejected=drops,
                groups=['S','Sio','G','Gio','H'],n=N,hash=mt.digest(rows.tobytes()))
    return rows,info


def main(tree,fixed,mixed,base,out):
    rows,meta = sample(tree,fixed,mixed,base)
    out.mkdir(exist_ok=True,parents=True)
    path,info = out/'fresh.npy',out/'fresh.json'
    if info.exists() or path.exists():
        assert json.loads(info.read_text()) == meta, 'Use a fresh output directory'
        np.testing.assert_array_equal(np.load(path),rows,strict=True)
    else:
        np.save(path,rows)
        info.write_text(json.dumps(meta,indent=2)+'\n')
    print('F112 inputs',meta['hash'],meta['rejected'])


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    main(*map(Path,sys.argv[1:]))
