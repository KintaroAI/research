"""F356. Compare projecting, reopening, and reopening at a known address."""
import numpy as np
import placement_probe as prev

N=64*768
MODES=('Message','Direct','Reopen','Pointer')


def panel(data,background):
    text,pos,_,terms,_=data
    slots=np.tile(np.random.default_rng(3561).permutation(np.arange(768)%4),64)
    assert np.array_equal(np.bincount(slots[:768]),np.full(4,192))
    x=np.tile(background,(64,1)).reshape(N,4,16)
    x[np.arange(N),slots]=text[1536:]
    where=slots*16+np.tile(pos[:768],64)
    assert (x.reshape(N,64)[np.arange(N),where]==np.repeat(terms,768)).all()
    return x.reshape(N,64),where,slots


def take(data,indices):
    return data[np.arange(len(data)),indices]


def reduce(message,direct,keys,index):
    return dict(Message=message,Direct=direct,Reopen=keys.mean(1,dtype='f8'),
                Pointer=take(keys,index))


def groups(data):
    return prev.tree.unit(data.reshape(64,768,-1).mean(1,dtype='f8'))


def reads(pred,ids,pos):
    assert pred.shape==ids.shape and np.all((pos>=0)&(pos<ids.shape[1]))
    ok=pred==ids
    slot=pos//16
    marks=take(ok,pos)
    pieces=take(ok.reshape(len(ok),-1,16),slot).all(1)
    return dict(token=float(ok.mean()),whole=float(ok.all(1).mean()),
                piece=float(pieces.mean()),noun=float(marks.mean()),
                by_slot=[float(marks[slot==j].mean()) for j in range(ids.shape[1]//16)])


def verdict(table,length,name):
    part=str(length)+'-'+name
    v=table['Paired'][part]
    r=table['Paired']['read'+str(length)]
    gain=v['purity']-max(table[k][part]['purity'] for k in ('Copy','Unpaired'))
    return prev.verdict(v['purity'],gain,v['hit'],min(v['by_bank']),sum(x>.125 for x in v['by_group']),
                        v['q99'],min(r['piece'],r['noun']))


def controls():
    import json
    prev.controls()
    for group in (2,4):
        x=np.arange(group*group*3).reshape(group,group,3)
        slot=np.arange(group)
        q=reduce(x[:,0],x[:,1],x,slot)
        np.testing.assert_array_equal(q['Pointer'],x[slot,slot])
        np.testing.assert_array_equal(q['Reopen'],(x[:,0]+x[:,-1])*.5)
        target=np.arange(group*16*group).reshape(group,-1)
        pos=slot*16+1
        test=target.copy()
        test[0,2]=-1
        test[1,17]=-1
        r=reads(test,target,pos)
        assert json.loads(json.dumps([r,prev.verdict(.5,.2,.5,.5,6,.2,r['piece'])]))[0]==r
        assert r['piece']==1-2/group and r['noun']==1-1/group
        assert r['by_slot'][0]==1 and r['by_slot'][1]==0
