"""F288. Controlled noun replacements, reference directions and packet arithmetic."""
from itertools import product

import numpy as np
from tokenizers import Tokenizer
from audit257 import load

WORDS = ('dog cat puppy kitten boy girl man woman king queen prince princess '
         'father mother son daughter brother sister dad mom').split()
GROUPS = ('Pets','People','Royalty','Family','Relatives')
NAMES = ['Tim Tom Ben Sam Lily Sue Lucy Mia'.split(),'Max Bob Joe Alex Kate Jane Emma Kim'.split()]
ENDS = [
    ['by the river,in the garden,at the park,near the tree,near the house,at the zoo,in the street,on the road',
     'near home,at school,one day,last night,this morning,near town,in town,at noon'],
    ['in the woods,at the beach,near the store,on the hill,in the forest,in the yard,on the farm,by the lake',
     'in school,outside today,yesterday morning,at home,that day,inside today,last week,near school']]
READERS = ('F263Mean','F263Vector','F259Mean','F259Vector','G4')
METHODS = ('Plain','Target','Direct','Inverse','Unrelated','Position','Swap','Analogy','Anti')
TRACE = ('Plain',*[f't{i}' for i in range(1,8)],'Direct')
DIMS = (5,2,2,2,8,8)  # group, noun pair, source side, position, context name, ending
N = 2560
IX = np.indices(DIMS).reshape(6,N).T
POSITIONS = IX[:,3]+3
REVERSE = np.arange(N).reshape(DIMS)[:,:,::-1].ravel()
OTHER = np.arange(N).reshape(DIMS)[:,::-1].ravel()


def sentences(split):
    result = []
    for w,j,a,k in product(range(20),range(2),range(8),range(8)):
        name = NAMES[split][a]
        action = ['saw','found'][split]
        det = 'a' if w<12 else 'his' if a<4 else 'her'
        modifier = (['little','small'] if w<12 else ['own','dear'])[split]
        words = [name,action,det]+[modifier]*j+[WORDS[w],ENDS[split][j].split(',')[k]]
        result.append(' '+' '.join(words)+'.')
    return result


def panel(f257):
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    strings = sentences(0)+sentences(1)
    data = np.asarray([x.ids for x in tok.encode_batch_fast(strings)],dtype='<u2')
    assert data.shape==(2*N,8) and len(set(map(bytes,data)))==2*N
    for i,(row,text) in enumerate(zip(data,strings,strict=True)):
        assert b''.join(pieces[k] for k in row)==text.encode()
        assert pieces[row[POSITIONS[i%N]]]==(' '+WORDS[(i%N)//128]).encode()
    ref,test = data[:N],data[N:]
    for block in (ref,test):
        np.testing.assert_array_equal(block!=block[REVERSE],np.arange(8)==POSITIONS[:,None])
        assert len(set(block[:,0]))==8 and len(set(block[:,1]))==1
    assert set(ref[:,0]).isdisjoint(test[:,0]) and ref[0,1]!=test[0,1]
    return ref,test


def overlap(f257,ref,test,chunk=1<<22):
    """Count distinct complete 8-ID inputs occurring at any training offset."""
    stream = np.memmap(f257/'train.bin',mode='r',dtype='<u2')
    visible = set(map(bytes,np.concatenate([ref,test])))
    seen = set()
    for start in range(0,len(stream)-7,chunk):
        w = np.lib.stride_tricks.sliding_window_view(stream[start:start+chunk+7],8)
        candidate = ((w[:,1]==ref[0,1])|(w[:,1]==test[0,1])) & (w[:,-1]==ref[0,-1])
        seen.update(visible.intersection(map(bytes,w[candidate])))
    return dict(reference=sum(bytes(x) in seen for x in ref),evaluation=sum(bytes(x) in seen for x in test))


def unit(x):
    norm = np.linalg.norm(x,axis=-1,keepdims=True)
    assert np.all(norm>0) and np.isfinite(norm).all()
    return x/norm


def unpack(wire):
    assert wire.dtype==np.uint8 and wire.shape[1]==12
    ints = wire.reshape(len(wire),4,3).astype('i8') @ np.array([1,256,65536])
    return np.stack([ints%4096,ints//4096],axis=1)


def pack(codes):
    assert codes.shape==(len(codes),2,4) and codes.dtype.kind in 'iu'
    assert codes.min()>=0 and codes.max()<4096
    x = codes[:,0].astype('i8')+(codes[:,1].astype('i8')<<12)
    return (x[...,None]>>np.array([0,8,16])).astype('u1').reshape(len(codes),12)


def values(wire,table):
    assert wire.dtype==np.uint8 and wire.ndim==2
    if table is None:
        assert wire.shape[1]==1024
        return np.ascontiguousarray(wire).view('<f2').reshape(len(wire),2,256).astype('f8')
    assert table.shape==(4096,4,64) and table.dtype==np.float64
    return table[unpack(wire),np.arange(4)].reshape(len(wire),2,256)*.5


def project(x,table):
    """Keep the original continuous wire size, or send eight actual dictionary IDs."""
    assert x.shape==(len(x),2,256) and x.dtype==np.float64
    if table is None:
        return np.ascontiguousarray(unit(x),dtype='<f2').view('u1').reshape(len(x),1024)
    v = unit(x.reshape(-1,4,64))
    codes = np.empty((len(v),4),dtype='i8')
    for k in range(4):
        dictionary = np.ascontiguousarray(table[:,k])
        for j in range(0,len(v),512):
            block = v[j:j+512,k]
            codes[j:j+512,k] = (block@dictionary.T).argmax(axis=1)
    return pack(codes.reshape(len(x),2,4))


def directions(reference):
    """Input shape is [2560,2,256]. This function never receives an evaluation row."""
    x = reference.reshape(*DIMS,2,256)
    d = np.mean(x[:,:,::-1]-x,axis=(4,5))
    np.testing.assert_array_equal(d,-d[:,:,::-1])
    # Keep pair number and use the next two unrelated groups, both first nouns.
    alt = np.roll(x,-2,0)-np.roll(x,-1,0)
    u = np.mean(alt[:,:,0],axis=(3,4))
    u = np.stack([u,-u],axis=2)
    def length(z):
        return np.sqrt(np.sum(z*z,axis=(-1,-2),keepdims=True))
    u = u*(length(d)/length(u))
    assert np.all(length(d)>0) and np.isfinite(u).all()
    np.testing.assert_allclose(length(d),length(u),rtol=1e-12,atol=1e-15)
    return dict(Direct=d,Inverse=-d,Unrelated=u,Position=d[:,:,:,::-1],
                Swap=d[:,:,:,::-1,::-1],Analogy=d[:,::-1],Anti=-d[:,::-1])


def edits(reference,source,table,trace):
    """Pointwise addition after estimating all directions from the disjoint reference."""
    ops = directions(values(reference,table))
    x = values(source,table)
    assert x.shape==(N,2,256)
    output = dict(Plain=source.copy())
    if trace:
        ops.update({k:ops['Direct']*(i/8) for i,k in enumerate(TRACE) if 0<i<8})
    for name,d in ops.items():
        shifted = x+d.reshape(40,2,256).repeat(64,axis=0)
        output[name] = project(shifted,table)
    return output,ops


def alignment(reference,source,table):
    """After editing only. The decoder and edited packets never see this diagnostic."""
    ref = directions(values(reference,table))
    test = values(source,table).reshape(*DIMS,2,256)
    target = (test[:,:,::-1]-test).reshape(40,64,512)
    def norm(x):
        return np.linalg.norm(x,axis=-1)
    result = {}
    for k,d in ref.items():
        v = d.reshape(40,1,512)
        dot = np.sum(v*target,axis=-1)
        cos = dot/np.maximum(norm(v)*norm(target),1e-30)
        result[k] = dict(norm=float(norm(v).mean()),cosine=float(cos.mean()),
                         by_position=cos.reshape(*DIMS).mean(axis=(0,1,2,4,5)).tolist(),
                         by_group=cos.reshape(5,-1).mean(axis=1).tolist())
    return dict(actual_norm=float(norm(target).mean()),coincident=int((norm(target)==0).sum()),
                directions=result)
