"""F441. Extract current-passage names from training text without a dictionary of answers."""
import re
import numpy as np
from subword_common import load,stream

TRAIN = 131072
VALID = 4096
MASK = 10000
OFFSETS = np.r_[-24:0,1:25]
QUERY = np.arange(-32,0)


def lexicon(f257):
    train = stream(f257,'train')[10_000_000:15_000_000]
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    table = {w:i for i,w in enumerate(pieces)}
    top = np.array([table.get(b' '+w.strip(),0) if re.fullmatch(rb' ?[A-Z][a-z]{1,12}',w) else 0
                    for w in pieces])
    prev = np.array([not w.endswith((b'.',b'?',b'!',b'"',b':',b'\n',b' ')) for w in pieces])
    complete = np.array([not w[:1].isalpha() for w in pieces])
    x = np.where(complete[train[2:]],top[train[1:-1]],0)
    full = np.bincount(x,minlength=MASK)
    mid = np.bincount(x[prev[train[:-2]]],minlength=MASK)
    allowed = (mid>16)&(mid>.1*full)&(np.arange(MASK)!=0)
    labels = np.where(allowed[top],top,0).astype('i4')
    weights = -np.log((np.bincount(train,minlength=MASK)+1)/(len(train)+MASK))
    return dict(labels=labels,complete=complete,weights=np.r_[weights,0.],
                both=np.array([b'\n\n' in v for v in pieces]),
                start=np.array([v.startswith(b'\n') for v in pieces]),
                end=np.array([v.endswith(b'\n') for v in pieces]))


def separators(text,lex):
    both = lex['both'][text]
    both[1:] |= lex['start'][text[1:]]&lex['end'][text[:-1]]
    return np.flatnonzero(both)


def matches(ids,lex,check):
    borders = separators(ids,lex)
    ix = np.flatnonzero((lex['labels'][ids[:-1]]!=0)&lex['complete'][ids[1:]])
    ix = ix[(ix>=24)&(ix>borders[0])&(ix<borders[-1])]
    story = np.searchsorted(borders,ix)
    spelling = lex['labels'][ids[ix]]
    order = np.lexsort((ix,spelling,story))
    p,b,w = ix[order],story[order],spelling[order]
    ok = ((b[:-1]==b[1:]) & (w[:-1]==w[1:]) & (np.diff(p)>=58)&(np.diff(p)<=368))
    a,q,group = p[:-1][ok],p[1:][ok],b[:-1][ok]
    order = np.lexsort((q,group))
    choice = order[np.r_[True,np.diff(group[order])!=0]]
    pairs = np.stack((a[choice],q[choice]),axis=1)
    assert len(np.unique(group[choice]))==len(choice)
    if check:
        expect = []
        for left,right in zip(borders[:250],borders[1:251]):
            last = {}
            for j in range(max(24,left+1),right):
                name = lex['labels'][ids[j]]
                if name and lex['complete'][ids[j+1]]:
                    if name in last and 58<=j-last[name]<=368:
                        expect.append([last[name],j])
                        break
                    last[name] = j
        assert len(expect)>10
        np.testing.assert_array_equal(pairs[:len(expect)],expect)
    return pairs


def mask(x,lex):
    return np.where(lex['labels'][x]>0,MASK,x).astype('i4')


def corpus(f257,lex):
    text = stream(f257,'train')
    chunks = []
    for start in range(15_000_000,len(text)-10_000_000,10_000_000):
        pts = matches(text[start:start+10_000_000],lex,not chunks)
        chunks.append(pts+start)
        if sum(map(len,chunks))>=TRAIN+VALID:
            break
    pairs = np.concatenate(chunks)[:TRAIN+VALID]
    assert len(pairs)==TRAIN+VALID and np.all(pairs[1:,1]>pairs[:-1,1])
    a,b = pairs.T
    assert np.all(b-32>a+24) and np.array_equal(lex['labels'][text[a]],lex['labels'][text[b]])
    return pairs,mask(text[a[:,None]+OFFSETS],lex),mask(text[b[:,None]+QUERY],lex)


def one(seq,pos,lex):
    # pos is the last visible token. Slicing first excludes any answer or padding.
    prefix = seq[:pos+1]
    ids = np.arange(24,pos-512+1)
    candidates = ids[(lex['labels'][prefix[ids]]!=0)&lex['complete'][prefix[ids+1]]]
    views = mask(prefix[candidates[:,None]+OFFSETS],lex)
    query = mask(prefix[pos+1+QUERY],lex)
    return candidates,views,query


def panel(x,q,lex,check=False):
    items = []
    for examples,pos in zip(x,q,strict=True):
        record = one(examples[0],pos,lex)
        for a,b in zip(record,one(examples[1],pos,lex)):
            np.testing.assert_array_equal(a,b)
        if check:
            changed = examples[1].copy()
            changed[pos+1:] = (changed[pos+1:]+123)%MASK
            for a,b in zip(record,one(changed,pos,lex)):
                np.testing.assert_array_equal(a,b)
        items.append(record)
    positions,neighbors,question = zip(*items)
    offsets = np.cumsum([0]+list(map(len,positions)))
    return np.concatenate(positions),np.concatenate(neighbors),np.stack(question),offsets
