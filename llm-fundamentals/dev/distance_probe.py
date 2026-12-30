"""F366. Matched central copying and two possible distances for the prediction task."""
import numpy as np
import ordering_probe as order

ARMS=('Near','Far','Blend')
N=262144


def positions(train,blocked):
    rng=np.random.default_rng(3661)
    # Reject boundary-crossing candidates and duplicates before assigning the arms.
    seen=set()
    parts=[]
    # Almost every proposal crosses a newline. Precompute eligibility once,
    # preserving exactly the PCG64 proposal stream and first-accepted order.
    illegal=blocked[train]
    for delta in (1,2,4,8,16,32,48):
        illegal=illegal[delta:] | illegal[:-delta]
    assert len(illegal)==len(train)-111 and len(illegal)-illegal.sum()>=N
    while len(seen)<N:
        idx=rng.integers(len(train)-111,size=65536)
        valid=~illegal[idx]
        new=[i for i in dict.fromkeys(idx[valid]) if i not in seen]
        seen.update(new)
        parts.append(new)
    return np.concatenate(parts)[:N]


def diets(ids,copy,mask):
    near=ids[:,24:88]
    far=ids[:,(32*np.arange(4)[:,None]+np.arange(16)).ravel()]
    blend=np.where(mask[:,None],near,far)
    return {k:np.column_stack([a,copy,np.zeros(len(a),dtype=ids.dtype)])
                for k,a in zip(ARMS,(near,far,blend),strict=True)}


def build(train,blocked):
    start=positions(train,blocked)
    assert len(np.unique(start))==N
    text=train[start[:,None]+np.arange(112)]
    assert not blocked[text].any()
    copy=text[:,24:88].copy()
    rng=np.random.default_rng(3662)
    ix=rng.random(copy.shape,dtype='f4').argsort(axis=1)[:,:8]
    np.put_along_axis(copy,ix,rng.integers(10000,size=ix.shape,dtype='<u2'),axis=1)
    mask=np.random.default_rng(3663).permuted(np.tile(np.arange(32)<16,(N//32,1)),axis=1).ravel()
    return start,mask,diets(text,copy,mask)


def validate(train,blocked,start,mask,packets):
    assert np.all(mask.reshape(-1,32).sum(1)==16)
    np.testing.assert_array_equal(start,positions(train,blocked))
    # Independent check of the exact first proposals and every accepted window.
    idx=np.random.default_rng(3661).integers(len(train)-111,size=65536)
    prefix=list(dict.fromkeys(idx[~blocked[train[idx[:,None]+np.arange(112)]].any(1)]))
    np.testing.assert_array_equal(start[:len(prefix)],prefix)
    x=train[start[:,None]+np.arange(112)]
    near,far,blend=[packets[k] for k in ARMS]
    np.testing.assert_array_equal(near[:,:64],x[:,24:88])
    for i in range(4):np.testing.assert_array_equal(far[:,i*16:(i+1)*16],x[:,i*32:i*32+16])
    np.testing.assert_array_equal(far[:,64:],near[:,64:])
    assert np.all((far[:,64:128]!=x[:,24:88]).sum(1)<=8)
    for use,z in [(mask,near),(~mask,far)]:
        np.testing.assert_array_equal(blend[use],z[use])
    x[:,16:32]=x[:,48:64]=x[:,80:96]=10001
    changed=diets(x,near[:,64:128],mask)
    np.testing.assert_array_equal(changed['Far'],far)


def other(windows,gap):
    n=len(windows)
    rng=np.random.default_rng(36630+gap)
    ranks=rng.permuted(np.tile(np.arange(4,dtype='u1'),(n,1)),axis=1)
    offsets=32+(16+gap)*ranks.astype(int)
    ids=windows[np.arange(n)[:,None,None],offsets[:,:,None]+np.arange(16)]
    return dict(perm=ranks,ids=ids)


def rule(rate,links,gain,base,lower,near,read):
    separated=rate>=.10 and links>=.30 and gain>=.03-1.e-12 and base>0
    retained=near>=.45 and read>=.85
    result='negative' if not separated or not retained else 'inconclusive' if lower<=0 else 'success'
    return dict(decision=result,separated=bool(separated),retained=bool(retained))


def compare(views,hit,reads,k):
    def result(name):return views[name]['Student']
    v=result('Gap')[k]['rates']
    gaps={j:order.interval(hit[k].astype('f8')-hit[j]) for j in ('Near','Split')}
    lower=min(b['ci95'][0] for b in gaps.values())
    return dict(gaps=gaps,**rule(v['exact'],v['edges'],gaps['Near']['mean'],gaps['Split']['mean'],
                lower,result('Contiguous')[k]['rates']['exact'],reads[k]['new']['exact']['estimate']))


def controls():
    order.controls()
    x=[.10,.30,.03,.02,.01,.45,.85]
    assert rule(*x)['decision']=='success'
    for i in range(len(x)):
        bad=x.copy()
        bad[i]-=.04
        assert rule(*bad)['decision']==('inconclusive' if i==4 else 'negative')
    ids=np.tile(np.arange(224),(256,1))
    for g in (8,32):
        a=other(ids,g)
        assert (np.diff(np.sort(a['ids'][:,:,0],axis=1))==16+g).all()
