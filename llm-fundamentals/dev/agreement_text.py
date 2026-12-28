"""F116. Fresh tests and preselected streaming rows, disjoint from F114 and earlier samples."""
from pathlib import Path
import json
import sys

import numpy as np

from commitment_text import (BOOK, DATA07, F112, N, SWAP, WIDTH, check, history,
                             mt, reject, story_file, windows)

F114 = '73e9214a75ab2c9b64a20cb5b43d620e907ff6da4d047806ddfb4471508a7ec1'
DATA08 = '229d47021d3fcdf28359a5a9a8f60e400e4c89318705fa42abc02740f9d7ac77'
SEED = 2949
GROUPS = ['S','Sio','G','Gio','H']


def previous(tree,fixed,mixed,base,prior,early):
    seen,stories = history(tree,fixed,mixed,base,prior)
    check(early,F114,['fresh.json','fresh.npy'])
    seen.update(windows(np.load(early/'fresh.npy').tobytes(),48))
    ids = json.loads((early/'fresh.json').read_bytes())['sources']
    records = story_file('data07',DATA07)
    stories.update(mt.normalize(records[pos]['story']) for pos,_ in ids['G']+ids['H'])
    assert len(stories)==4*N
    return seen,stories


def select(tree,fixed,mixed,base,prior,early):
    seen,stories = previous(tree,fixed,mixed,base,prior,early)
    rng = np.random.default_rng(SEED)
    sources = {k:[] for k in 'SGH'}
    chosen = {k:[] for k in 'SGH'}
    rejected = {k:dict(within=0,pair=0,history_or_selected=0,story=0) for k in 'SGH'}

    def accept(k,text,pos,full=None):
        reason = 'story' if full in stories else reject(seen,text,k!='H')
        if reason:
            rejected[k][reason] += 1
        else:
            sources[k].append(pos)
            chosen[k].append(text)
            if full is not None:
                stories.add(full)

    raw = (tree/'pg100.txt').read_bytes()
    assert mt.digest(raw)==BOOK
    book = raw.decode().split('From fairest creatures',1)[1].split('*** END OF THE PROJECT',1)[0]
    text = mt.normalize('From fairest creatures'+book)
    for start in (WIDTH*rng.permutation(len(text)//WIDTH)).tolist():
        accept('S',text[start:start+WIDTH],start)
        if len(chosen['S'])==N:
            break
    entries = story_file('data08',DATA08)
    tag = {v:k for k,v in mt.TAGS.items()}
    for i in rng.permutation(len(entries)).tolist():
        item = entries[i]
        k = tag.get(item['source'])
        if not k or len(chosen[k])==N:
            continue
        story = mt.normalize(item['story'])
        if len(story)>=WIDTH:
            p = int(rng.integers(len(story)-WIDTH+1))
            accept(k,story[p:p+WIDTH],[i,p],story)
        if len(chosen['G'])==len(chosen['H'])==N:
            break
    assert all(len(rows)==N for rows in chosen.values())
    s,g,h = (b''.join(chosen[k]) for k in 'SGH')
    blob = s+s.translate(SWAP)+g+g.translate(SWAP)+h
    # Sample positions independently by base source, paired across spellings.
    timing = np.random.default_rng(2952)
    ids = {k:timing.permutation(N)[:16] for k in 'SGH'}
    timed = {k:(i*N+ids[k[0]]).tolist() for i,k in enumerate(GROUPS)}
    meta = dict(seed=SEED,book=BOOK,shard=DATA08,prior=F112,early=F114,sources=sources,
                rejected=rejected,groups=GROUPS,n=N,timed=timed,hash=mt.digest(blob))
    return np.frombuffer(blob,np.uint8).reshape(5*N,WIDTH),meta


def main(tree,fixed,mixed,base,prior,early,out):
    rows,info = select(tree,fixed,mixed,base,prior,early)
    out.mkdir(exist_ok=True,parents=True)
    array,meta = out/'fresh.npy',out/'fresh.json'
    if array.exists() or meta.exists():
        assert info==json.loads(meta.read_text())
        np.testing.assert_array_equal(rows,np.load(array),strict=True)
    else:
        np.save(array,rows)
        meta.write_text(json.dumps(info,indent=2)+'\n')
    print('F116 selected',info['hash'],info['rejected'])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    main(*map(Path,sys.argv[1:]))
