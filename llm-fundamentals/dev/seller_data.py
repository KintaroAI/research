"""F378. Synthetic direction labels, charge/pay transfer and lexical meaning control."""
from itertools import product
import re

import numpy as np

from attachment_panel import token
from handoff377_panel import VERBS,FRESH,OBJECTS

eq=np.testing.assert_array_equal


def charge(tok,source):
    rows=[]
    for block,a,f,p,y in np.ndindex(32,2,2,2,2):
        pair=FRESH[block%8]
        x,z=pair[f^y],pair[1^f^y]
        verb=('charged','paid')[f]
        article=('a','the')[a]
        phrase=f'{x} {verb} {z} for {article} {OBJECTS[block//8]}'
        line=' Today '+phrase+'.' if p else ' '+phrase+' today.'
        ids=tok.encode(line).ids
        assert len(ids)==8 and tok.decode(ids)==line
        rows.append(ids)
    panel={k:source[k][:1024] for k in ('q','r','y','block','inverse','position','moved')}
    panel.update(names=source['names'],prep=source['prep'],paid=np.array(token(tok,' paid')),
                 ids=np.asarray(rows,'<u2'))
    assert len(set(map(bytes,panel['ids'])))==512
    q,r=panel['q'],panel['r']
    a,b=panel['ids'][r[:,0]],panel['ids'][r[:,1]]
    eq(np.sort(a),np.sort(b))
    assert ((a!=b).sum(1)==2).all()
    eq((a!=b),np.isin(a,panel['names']))
    x,y=panel['ids'][q],panel['ids'][r[np.arange(len(q)),panel['y']]]
    assert np.all((x==token(tok,' for')).any(1)) and np.all((y==token(tok,' for')).any(1))
    who=lambda row:row[np.isin(row,panel['names'])].reshape(-1,2)[:,0]
    eq(who(x)!=who(y),panel['inverse'])
    eq(np.isin(x,panel['names']).argmax(1)!=np.isin(y,panel['names']).argmax(1),panel['moved'])
    return panel


def meanings(tok,d):
    # Keep the paired inverse reading and change only its verb.
    take=np.flatnonzero(d['inverse'])
    q=d['q'][take].repeat(2)
    yes=d['r'][take,d['y'][take]].repeat(2)
    no=(yes+512*(1+np.arange(len(q))%2))%1536
    good=d['ids'][yes]
    other=d['ids'][no]
    assert ((good!=other).sum(1)==1).all()
    verbs=np.asarray([[token(tok,' '+v) for v in pair] for pair in VERBS])
    eq(good[good!=other],verbs[yes//512,yes//4%2])
    eq(other[good!=other],verbs[no//512,no//4%2])
    eq(q//512,yes//512)
    assert (q//4%2!=yes//4%2).all()
    y=np.random.default_rng(3780).integers(2,size=len(q))
    r=np.stack([yes,no],1)
    r[y==1]=r[y==1,::-1]
    return dict(q=q,r=r,y=y,kind=q//512,alt=no//512)


def forms(tok):
    # The two reserved negative entries stand for the supplier and recipient.
    t=lambda word:token(tok,' '+word)
    objects='cup hat kite doll car ring bag box'.split()
    choices=[]
    for n in objects:
        rows=set()
        for inverse,flat,second,pos in np.ndindex(2,2,2,2):
            subject,other=(-2,-1) if inverse else (-1,-2)
            verb=(('handed','passed'),('took','got'))[inverse][second]
            for art,adj,time in product(('a','the'),('red','blue','old','new'),('later','yesterday')):
                if flat:
                    det=token(tok,"'s") if inverse else t(art)
                    body=[subject,t(verb),other,det,t(adj),t(n)]
                else:
                    body=[subject,t(verb),t(art),t(n),t('from' if inverse else 'to'),other]
                row=[t(time.title()),*body] if pos else [*body,t(time)]
                rows.add(tuple(row+[token(tok,'.')]))
        choices.append(np.asarray(sorted(rows),dtype='i4'))
    return np.stack(choices)


def generate(rng,templates,people,batches):
    # Generate two independent renderings. Keep both transfers in each.
    ids=np.empty((batches,2,256,8),'<u2')
    correct=np.empty((batches,256),np.int64)
    displaced=np.empty_like(correct)
    for b in range(batches):
        names=rng.choice(people,256,replace=False).reshape(128,2)
        item=rng.integers(8,size=128)
        choices=rng.integers(templates.shape[1],size=(2,128))
        frames=templates[item[None,:],choices].repeat(2,1)
        first=names.ravel()
        second=names[:,::-1].ravel()
        rendered=np.where(frames==-1,first[None,:,None],
                          np.where(frames==-2,second[None,:,None],frames))
        ix=rng.permutation(256)
        ids[b,0]=rendered[0]
        ids[b,1]=rendered[1,ix]
        correct[b]=np.argsort(ix)
        flip=rng.permutation(128)%2
        displaced[b]=correct[b,np.arange(256)^flip.repeat(2)]
    return dict(ids=ids,match=correct,displaced=displaced)


def synthetic(tok,panels):
    templates=forms(tok)
    used=set(np.vstack([d['ids'] for d in panels.values()]).ravel())
    common={token(tok,' '+x) for x in ('a','the','from','to')}|{token(tok,'.')}
    assert used.intersection(templates.ravel())<=common
    banned=set(templates.ravel())|used
    pool=[i for i in range(4,10000) if i not in banned and
          re.fullmatch(' [A-Za-z]{2,}',tok.decode([i])) and tok.encode(tok.decode([i])).ids==[i]]
    rng=np.random.default_rng(3781)
    people=rng.permutation(pool)
    fit=generate(rng,templates,people[512:],128)
    pilot=generate(rng,templates,people[:512],8)
    assert not set(people[:512]).intersection(fit['ids'].ravel())
    meta=dict(vocabulary=people,templates=templates)
    for data in (fit,pilot):
        x=data['ids']
        assert set(x.ravel()).intersection(used)<=common
        for (a,b),m,h in zip(x,data['match'],data['displaced'],strict=True):
            eq(np.sort(m),np.arange(256))
            eq(np.sort(h),np.arange(256))
            swap=m!=h
            assert swap.sum()==128 and (swap[::2]==swap[1::2]).all()
            eq(h[swap],m[(np.arange(256)^1)[swap]])
            for rows in (a,b[m]):
                assert ((rows[::2]!=rows[1::2]).sum(1)==2).all()
                eq(np.sort(rows[::2]),np.sort(rows[1::2]))
            x1=a[np.isin(a,people)].reshape(-1,2)
            x2=b[m][np.isin(b[m],people)].reshape(-1,2)
            eq(np.sort(x1),np.sort(x2))
            assert np.unique(x1).size==256
    return fit,pilot,meta
