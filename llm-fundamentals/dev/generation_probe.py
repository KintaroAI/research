"""F403. Sample another stream and check all three generations of 64-ID messages."""
import numpy as np
import scale_heads as scale

ARMS=('Latest','First')
WRITES=('old','middle','new')


def schedule(train,vocab,excluded,check=False):
    n=16*scale.STEPS
    excluded=set(excluded)
    rng=np.random.default_rng(4031)
    offsets={}
    while len(offsets)<n:
        proposal=rng.integers(len(train)-127,size=32768)
        ids=train[proposal[:,None]+np.arange(128)]
        ok=scale.complete(ids,vocab)
        offsets.update(dict.fromkeys(i for i in proposal[ok] if i not in excluded))
    starts=np.fromiter(offsets,dtype='i8',count=n)
    assert len(np.unique(starts))==n and not excluded.intersection(starts)
    original=train[starts[:,None]+np.arange(128)]
    if check:
        assert all(b'\n\n' not in b''.join(vocab[k] for k in row) for row in original)
    clean=original.reshape(-1,64)
    rng=np.random.default_rng(4032)
    slots=rng.random(clean.shape,dtype='f4').argsort(axis=1)[:,:8]
    ids=rng.integers(10000,size=slots.shape,dtype='<u2')
    changed=clean.copy()
    np.put_along_axis(changed,slots,ids,axis=1)
    if check:
        assert (np.diff(np.sort(slots,axis=1),axis=1)>0).all()
        np.testing.assert_array_equal(changed[np.arange(len(clean))[:,None],slots],ids)
        plain=changed.copy()
        np.put_along_axis(plain,slots,np.take_along_axis(clean,slots,1),axis=1)
        np.testing.assert_array_equal(plain,clean)
    return starts,np.column_stack((clean,changed)).reshape(scale.STEPS,32,128)


def changes(first,second):
    rng=np.random.default_rng(4033)
    d=first.astype(float)-second
    draws=np.hstack([d[rng.integers(len(d),size=(100,len(d)))].mean(1) for _ in range(50)])
    return dict(mean=float(d.mean()),ci95=np.quantile(draws,[.025,.975]).tolist())


def measure(a,initial):
    before={}
    now={}
    rates={}
    for k in WRITES:
        before[k]=(initial[k]==a['ids']).all(1)
        same=a[k]==a['ids']
        h=now[k]=same.all(1)
        rates[k]=dict(exact=int(h.sum()),lost=int((before[k]&~h).sum()),
                      repaired=int((h&~before[k]).sum()),token=float(same.mean()),
                      delta=changes(h,before[k]))
    return rates,now


def status(steps,read,short,long,changes):
    if steps!=scale.STEPS or read<.85 or short<.45 or long<.4:return 'negative'
    if min(z['mean'] for z in changes)<-.05:return 'negative'
    return 'success' if min(z['ci95'][0] for z in changes)>-.05 else 'inconclusive'


def controls():
    ok=dict(mean=-.04,ci95=[-.049,-.031])
    x=[12288,.85,.45,.40,[ok,ok,ok,ok]]
    assert status(*x)=='success'
    for j in range(4):
        alt=x.copy()
        alt[j]-=.01
        assert status(*alt)=='negative'
    assert status(*x[:4],[dict(mean=0,ci95=[-.05,.05])])=='inconclusive'
    assert status(*x[:4],[dict(mean=-.06,ci95=[-.07,-.05])])=='negative'
