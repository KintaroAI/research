"""F377. Fully crossed actor, word order and transfer direction."""
import numpy as np

from binding_panel import FRESH
from attachment_panel import token

VERBS=(('gave','received'),('sold','bought'),('lent','borrowed'))
OBJECTS=('ball','book','toy','bike')
SPLITS=('One','Two')
BRIDGE=' In other words,'
eq=np.testing.assert_array_equal


def render(name,b,a,f,p,y):
    x=OBJECTS[b//8%4]
    pair=FRESH[b%8]
    subject=pair[y^f]
    article=('a','the')[a]
    if name=='One':
        assert f==0
        body=f'{subject} carried {article} {x} to school'
    else:
        v=VERBS[b//32][f]
        target=pair[1^y^f]
        prep=('to','from')[f]
        body=f'{subject} {v} {article} {x} {prep} {target}'
    return ' Today '+body+'.' if p else ' '+body+' today.'


def source(tok,name,prior):
    n,f=(32,1) if name=='One' else (96,2)
    shape=(n,2,f,2,2)  # relation, object and people combined, article, form, position, source
    text=[render(name,*ix) for ix in np.ndindex(shape)]
    ids=np.asarray([tok.encode(x).ids for x in text],'<u2')
    assert len(set(map(bytes,ids)))==len(ids)==len(set(text)) and ids.shape[1]==8
    for x,row in zip(text,ids,strict=True):
        assert tok.decode(row.tolist())==x
    heads=np.array([[token(tok,' '+who) for who in pair] for pair in FRESH])
    assert len(np.unique(heads))==16 and not np.isin(heads,prior).any()
    assert (np.isin(ids,heads).sum(1)==f).all()
    b,qform,rform,qp,rp,label=np.indices((n,f,f,2,2,2)).reshape(6,-1)
    row=np.arange(len(ids)).reshape(shape)
    q=row[b,0,qform,qp,label]
    r=row[b,1,rform,rp]
    order=np.random.default_rng(3770+f).integers(2,size=len(b)//2).repeat(2)
    rev=order==1
    r[rev]=r[rev,::-1]
    y=label^order
    assert (q[::2]!=q[1::2]).all() and (y[::2]!=y[1::2]).all()
    eq(r[::2],r[1::2])
    eq(ids[q,qp],heads[b%8,label^qform])
    eq(ids[r[np.arange(len(y)),y],rp],heads[b%8,label^rform])
    u,v=ids[r[:,0]],ids[r[:,1]]
    assert ((u!=v).sum(1)==f).all()
    if f==2:
        eq(np.sort(u),np.sort(v))
        eq(ids[q,5+qp],heads[b%8,1^label^qform])
        eq(ids[r[np.arange(len(y)),y],5+rp],heads[b%8,1^label^rform])
    prompt=np.asarray(tok.encode(BRIDGE).ids,'<u2')
    assert len(prompt)==4
    for i,options in zip(q,r):
        for j in options:
            eq(tok.encode(text[i]+BRIDGE+text[j]).ids,np.r_[ids[i],prompt,ids[j]])
    return dict(ids=ids,q=q,r=r,y=y,block=b,inverse=qform!=rform,position=qp*2+rp,
                moved=qp!=rp,names=heads,prep=np.array([token(tok,' to'),token(tok,' from')]),bridge=prompt)


def eligible(d,read):
    blocks=1+int(d['block'].max())
    return (d['ids']==read).reshape(blocks,-1).all(1)


def counts(d,prior):
    ids=np.unique(d['ids'])
    return dict(total=len(ids),seen=int(np.isin(ids,prior).sum()),names_seen=0)


def gates(e):
    def rate(x):
        return (float(np.mean(x)),len(x))
    return dict(one=rate(e['One']),all=rate(e['Two']),
                **{v:rate(x) for (v,_),x in zip(VERBS,np.split(e['Two'],3),strict=True)})
