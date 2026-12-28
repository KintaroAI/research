"""F114. New disjoint passages, with both the F112 history and its confirmation set excluded."""
import json
from pathlib import Path
import sys

import numpy as np

from guarded_text import BOOK, DATA06, N, SWAP, WIDTH, mt, previous, reject, windows
from learning_text import check

F112 = 'a848576c781ea18bd63dc1c2d365a23276214e6cbede81a2e9ddd5a9e1663472'
DATA07 = '7ef75088ccb36f4b8d699eb51e306edbb29bf351d4cbcaac81348c41aa3a4d9c'
SEED = 2946


def story_file(name,stamp):
    data = mt.FILES['data03'][0].with_name(name+'.json').read_bytes()
    assert mt.digest(data) == stamp
    return json.loads(data)


def history(tree,fixed,mixed,base,prior):
    check(prior,F112,['fresh.npy','fresh.json'])
    seen = previous(tree,fixed,mixed,base)
    seen.update(windows(np.load(prior/'fresh.npy').tobytes(),48))
    ids = json.loads((prior/'fresh.json').read_text())['sources']
    records = story_file('data06',DATA06)
    stories = {mt.normalize(records[pos]['story']) for pos,_ in ids['G']+ids['H']}
    assert len(stories)==2*N
    return seen,stories


def select(tree,fixed,mixed,base,prior):
    seen,stories = history(tree,fixed,mixed,base,prior)
    rng = np.random.default_rng(SEED)
    sources = {k:[] for k in 'SGH'}
    chosen = {k:[] for k in 'SGH'}
    rejected = {k:dict(within=0,pair=0,history_or_selected=0,story=0) for k in 'SGH'}

    def accept(k,row,pos):
        reason = reject(seen,row,k!='H')
        if reason is not None:
            rejected[k][reason] += 1
            return False
        chosen[k].append(row)
        sources[k].append(pos)
        return True

    book = (tree/'pg100.txt').read_bytes()
    assert mt.digest(book)==BOOK
    short = book.decode().split('From fairest creatures',1)[1].split('*** END OF THE PROJECT',1)[0]
    text = mt.normalize('From fairest creatures'+short)
    for start in (WIDTH*rng.permutation(len(text)//WIDTH)).tolist():
        accept('S',text[start:start+WIDTH],start)
        if len(chosen['S'])==N:
            break

    entries = story_file('data07',DATA07)
    tag = {v:k for k,v in mt.TAGS.items()}
    for i in rng.permutation(len(entries)).tolist():
        rec = entries[i]
        k = tag.get(rec['source'])
        if not k or len(chosen[k])==N:
            continue
        story = mt.normalize(rec['story'])
        if len(story)<WIDTH:
            continue
        start = int(rng.integers(len(story)-WIDTH+1))
        if story in stories:
            rejected[k]['story'] += 1
        elif accept(k,story[start:start+WIDTH],[i,start]):
            stories.add(story)
        if len(chosen['G'])==len(chosen['H'])==N:
            break
    assert all(len(rows)==N for rows in chosen.values())
    s,g,h = (b''.join(chosen[k]) for k in 'SGH')
    raw = s+s.translate(SWAP)+g+g.translate(SWAP)+h
    meta = dict(seed=SEED,book=BOOK,shard=DATA07,prior=F112,sources=sources,rejected=rejected,
                n=N,groups=['S','Sio','G','Gio','H'],hash=mt.digest(raw))
    return np.frombuffer(raw,np.uint8).reshape(5*N,WIDTH),meta


def main(tree,fixed,mixed,base,prior,out):
    rows,info = select(tree,fixed,mixed,base,prior)
    out.mkdir(exist_ok=True,parents=True)
    array,meta = out/'fresh.npy',out/'fresh.json'
    if array.exists() or meta.exists():
        assert info==json.loads(meta.read_text())
        np.testing.assert_array_equal(rows,np.load(array),strict=True)
    else:
        np.save(array,rows)
        meta.write_text(json.dumps(info,indent=2)+'\n')
    print('F114 selected',info['hash'],info['rejected'])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    main(*map(Path,sys.argv[1:]))
