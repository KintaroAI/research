"""F534. Freeze the target vocabulary and separate locator training exposures."""
from pathlib import Path
import numpy as np
from audit257 import load,digest
from action_panel import VERBS,ADJECTIVES,CUES
from subword_categories import PREFIX
import recsa_mentions as mentions

HERE = Path(__file__).resolve().parent
ROLES = (PREFIX,*CUES)
TYPES = ('nouns','verbs','adjectives')
MASK = mentions.MASK
TRAIN,VALID = 65536,4096
STEPS = 4096
OFFSET = mentions.OFFSETS
QUERY = mentions.QUERY
DECOY = (330_000_000,350_000_000)
FILL = 380_000_000
EQ = np.testing.assert_array_equal


def path(root,n):
    folders = {257:'corpus',330:'referent',358:'actions',435:'length',441:'locate',520:'mining'}
    return root/f'exp_{n:05d}'/('001_'+folders[n])


def vocabulary(root,text):
    old = load(path(root,330)/'setup.json')
    nouns = np.concatenate([np.array(old[x]).reshape(8,4) for x in ('familiar','words')],1)
    words = np.stack([nouns,*[np.array(raw.split()).reshape(8,8) for raw in (VERBS,ADJECTIVES)]])
    pieces = [bytes.fromhex(x) for x in load(path(root,257)/'pieces.json')]
    tok = {x:i for i,x in enumerate(pieces)}
    ids = np.array([tok[b' '+w.encode()] for w in words.ravel()]).reshape(words.shape)
    assert len(np.unique(ids))==192
    with np.load(path(root,358)/'panel.npz') as ref:
        for i in range(2):
            EQ(np.sort(words[i+1].ravel()),np.sort(ref['terms'][i]))
            EQ(np.sort(ids[i+1].ravel()),np.sort(ref['markers'][i]))
    freq = np.bincount(text[10_000_000:15_000_000],minlength=MASK).astype('i8')
    order = np.argsort(-freq[ids],axis=-1,kind='stable')
    hidden = np.take_along_axis(ids,order[:,:,[1,2,5,6]],axis=-1).ravel()
    category = np.full(MASK,-1,dtype='i4')
    for i,group in enumerate(ids):
        category[group.ravel()] = i
    target = category>=0
    held = np.isin(np.arange(MASK),hidden)
    with np.load(path(root,441)/'pairs.npz') as v:
        mask = target|(v['labels']!=0)
        lex = {k:v[k] for k in ('start','end','both')}
    complete = np.array([not (p[:1].isalpha() or p.startswith((b"'",b'-','’'.encode()))) for p in pieces])
    return dict(lex,words=words,ids=ids,labels=mask,held=held,types=category,target=target,
                train=target&~held,freq=freq,complete=complete)


def mask(x,lex):
    return np.where(lex['labels'][x],MASK,x).astype('<u2')


def style(key,lex):
    ids = key[...,:24]
    both,first,last = [np.r_[lex[k],False] for k in ('both','start','end')]
    return both[ids].any(-1)|(first[ids[...,1:]]&last[ids[...,:-1]]).any(-1)


def repeated(chunk,lex):
    edges = mentions.separators(chunk,lex)
    pos = np.flatnonzero(lex['train'][chunk[:-1]]&lex['complete'][chunk[1:]])
    pos = pos[(pos>edges[0])&(pos<edges[-1])]
    story = np.searchsorted(edges,pos)
    word = chunk[pos]
    order = np.lexsort((pos,word,story))
    pos,w,s = pos[order],word[order],story[order]
    same = (w[1:]==w[:-1])&(s[1:]==s[:-1])
    step = np.diff(pos)
    keep = same&np.r_[True,~same[:-1]]&(step>=65)&(step<=225)&(pos[:-1]>=24)
    a,b = pos[:-1][keep],pos[1:][keep]
    start = edges[s[:-1][keep]-1]
    # If a story has several eligible words, prefer its rarer one.
    order = np.lexsort((b,lex['freq'][chunk[a]],start))
    take = order[np.r_[True,np.diff(start[order])!=0]]
    return np.stack([a[take],b[take]],1)


def choose(text,lex,first,last,n,rng):
    candidates = []
    for start in range(first*10**6,last*10**6,10**7):
        rows = repeated(text[start:start+10**7],lex)
        candidates.append(rows+start)
        if sum(map(len,candidates))>=3*n:
            break
    rows = np.concatenate(candidates)
    token = text[rows[:,0]]
    count = np.bincount(token,minlength=MASK)
    priority = np.argsort(rng.random(len(rows))*np.sqrt(count[token]))
    chosen = []
    tally = np.zeros(MASK,int)
    for i in priority:
        if tally[token[i]]>=n//10:
            continue
        chosen.append(i)
        tally[token[i]] += 1
        if len(chosen)==n:
            break
    assert len(chosen)==n and tally.max()<=n//10
    return rows[chosen]


def bank(text,lex):
    left,right = DECOY
    x = text[left+24:right-23]
    return left+24+np.flatnonzero(lex['train'][x[:-1]]&lex['complete'][x[1:]])


def training(text,lex):
    rng = np.random.default_rng(5341)
    pairs = np.concatenate([choose(text,lex,135,265,TRAIN,rng),
                            choose(text,lex,265,295,VALID,rng)])
    a,b = pairs.T
    assert a.min()-24>=135_000_000 and b.max()+1<295_000_000
    assert b[:TRAIN].max()+1<a[TRAIN:].min()-24 and (b-32>a+24).all()
    EQ(text[a],text[b])
    assert lex['train'][text[a]].all()
    counts = np.bincount(text[a[:TRAIN]],minlength=MASK)
    support = np.bincount(lex['types'][counts>0],minlength=3)
    assert min(support)>=16
    key = mask(text[a[:,None]+OFFSET],lex)
    query = mask(text[b[:,None]+QUERY],lex)
    offsets = bank(text,lex)
    assert offsets.min()-24>=DECOY[0] and offsets.max()+24<DECOY[1]
    extra = mask(text[offsets[:,None]+OFFSET],lex)
    kinds = style(extra,lex)
    print('training support',support,'decoys',np.bincount(kinds),'offsets',a.min(),b.max(),flush=True)
    return dict(pairs=pairs,key=key,query=query,offset=offsets,kind=kinds,positive=style(key,lex),
                counts=counts)
