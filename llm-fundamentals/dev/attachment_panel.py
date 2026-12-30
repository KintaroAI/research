"""F368. Materialize passages directly from the reviewed table in the locked plan."""
from pathlib import Path
import re

import numpy as np
from audit257 import digest,load
import action_panel as old
from subword_holdout import stems

HERE=Path(__file__).resolve().parent
SPEC=HERE.parent/'tasks/00356-subword-attachments.json'
WORDS='bow wave match trunk club line crane spring'.split()
PAIRS=(('Tim','Sam'),('Ben','Tom'))
MASK='Max'
# word, set, pair of names, side, sentence order by use, actor assignment
SHAPE=(8,2,2,2,2,2)
N=256
CHOICES=512


def clauses():
    path=SPEC.with_suffix('.md')
    assert digest(path)==load(SPEC)['plan_sha256']
    lines=[r for r in path.read_text().splitlines() if r.startswith('| ')][1:]
    assert len(lines)==32
    array=[]
    for i,r in enumerate(lines):
        word,number,side,x,y=map(str.strip,r.strip('|').split('|'))
        assert (word,number,side)==(WORDS[i//4],str(i//2%2+1),'AB'[i%2])
        for desc in (x,y):
            assert re.fullmatch('[a-z]+( [a-z]+){5}',desc)
            assert desc.split().count(word)==1
        array.append([x,y])
    assert len(set(sum(array,[])))==64
    return np.asarray(array).reshape(8,2,2,2)


def roots(pair,word):
    return set().union(*(stems(w) for s in pair for w in s.split() if w!=word))


def token(tok,piece):
    k,=tok.encode(piece).ids
    assert tok.decode([k])==piece
    return k


def assemble(tok):
    rows=clauses()
    heads=np.asarray([[token(tok,' '+n) for n in pair] for pair in PAIRS],'<u2')
    turn=token(tok,' '+MASK)
    assert len(set(heads.ravel())|{turn})==5
    expected=np.asarray([token(tok,' '+w) for w in WORDS],'<u2')
    tails=np.zeros((8,2,2,2,7),'<u2')
    for word,w in enumerate(WORDS):
        for g in range(2):
            a,b=rows[word,g]
            assert not roots(a,w)&roots(b,w)
            for s in range(2):
                for label,y in enumerate(rows[word,g,s]):
                    x=' '+y+'.'
                    z=tok.encode(x).ids
                    assert len(z)==7 and tok.decode(z)==x and z.count(expected[word])==1
                    assert z==[token(tok,' '+t) for t in y.split()]+[token(tok,'.')]
                    tails[word,g,s,label]=z
    texts=[]
    ids=[]
    for w,g,n,s,o,a in np.ndindex(SHAPE):
        phrase=''.join(' '+PAIRS[n][role^a]+' '+rows[w,g,s,role]+'.' for role in (o,1-o))
        z=tok.encode(phrase).ids
        assert tok.decode(z)==phrase and len(z)==16
        texts.append(phrase)
        ids.append(z)
    x=np.asarray(ids,'<u2')
    assert x.shape==(N,16) and len(set(map(bytes,x)))==N
    hidden=x.copy()
    hidden[:,[0,8]]=turn
    assert len(set(map(bytes,hidden)))==64
    for z in hidden:
        assert tok.encode(tok.decode(list(map(int,z)))).ids==z.tolist()
    eq=np.testing.assert_array_equal
    expanded=x.reshape(*SHAPE,16)
    swapped=expanded[...,::-1,:]
    eq(expanded[...,[0,8]],swapped[...,[8,0]])
    eq(np.sort(expanded,axis=-1),np.sort(swapped,axis=-1))
    eq((expanded!=swapped).sum(-1),np.full(SHAPE,2))
    eq(expanded[...,::-1,:,:],np.roll(expanded,8,axis=-1))
    answer=oracle(x,heads,tails)
    eq(answer,np.indices(SHAPE)[-1])
    return dict(ids=x,hidden=hidden,actors=heads,tails=tails),texts


def oracle(ids,actors,tails):
    """Evaluation only. Locate both actors and recover their uses via complete tails."""
    assign=np.full(SHAPE,-1,dtype=int)
    for idx,x in zip(np.ndindex(SHAPE),ids,strict=True):
        w,g,n,s,_,_=idx
        roles={}
        for phrase in x.reshape(2,8):
            person,=np.flatnonzero(actors[n]==phrase[0])
            reading,=np.flatnonzero((tails[w,g,s]==phrase[1:]).all(1))
            roles[person]=reading
        assert set(roles)==set(roles.values())=={0,1}
        assign[idx]=roles[0]
    return assign


def actor_order(ids,actors):
    """Reorder two complete sentences alphabetically using decoded first IDs only."""
    names={int(k):w for ks,pair in zip(actors,PAIRS) for k,w in zip(ks,pair)}
    result=[]
    for row in ids.reshape(-1,2,8):
        result.append(sorted(row,key=lambda sentence:names[int(sentence[0])]))
    return np.asarray(result,ids.dtype).reshape(-1,16)


def source(root):
    paths,_,tok,*_=old.sources(root)
    a,text=assemble(tok)
    return a,text,paths


def qualify(data,paths):
    targets=set(map(bytes,np.vstack([data['ids'],data['hidden']])))
    assert len(targets)==320
    names=np.unique(np.r_[data['actors'].ravel(),data['hidden'][0,0]])
    allowed=np.zeros(10000,bool)
    allowed[names]=True
    terms=np.unique(data['ids'])
    info={}
    for name,x in old.training(paths):
        hist=np.bincount(x.ravel(),minlength=10000)
        assert hist[terms].min()>0 and hist[names].min()>0
        windows=np.lib.stride_tricks.sliding_window_view(x,16,axis=-1)
        step=(1<<19) if x.ndim==1 else 8192
        count=0
        for i in range(0,len(windows),step):
            rows=windows[i:i+step]
            selected=rows[allowed[rows[...,0]]]
            assert targets.isdisjoint(np.ascontiguousarray(selected).view('V32').ravel().tolist())
            count+=len(selected)
        info[name]=dict(starts=windows.size//16,possible=count,min_exposure=int(hist[terms].min()))
    return info
