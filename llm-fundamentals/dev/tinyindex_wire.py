"""F338. Transmit and read fixed-length routing messages on a frozen tree."""
import numpy as np

import keyrate_codec as codec

RATES=(3,12,48)
QUANTIZED={64:(),128:(1.,),192:(.75,1.5,2.25)}
CANDIDATES=tuple(f'{family}{size}' for family in ('Fit','Sign') for size in RATES)+tuple(
    'Q'+str(size) for size in QUANTIZED)
ALL=('Half',)+CANDIDATES
DAMAGED=('Fit48','Q128')
LEVELS=7
LAYERS=254
BEAMS=(1,2,4,8,16,32,64,128)


def size(kind):
    assert kind in ALL
    return 1024 if kind=='Half' else int(''.join(c for c in kind if c.isdigit()))


def levels(unit,b):
    """Sign in the low bit, unsigned magnitude index in the remaining bits."""
    thresholds=QUANTIZED[b]
    mag=np.searchsorted(thresholds,np.abs(unit)*np.sqrt(512),side='right')
    return (2*mag+(unit>=0)).astype('u1')


def pack_scalar(x,b):
    assert x.shape==(len(x),512) and b in QUANTIZED
    v=levels(x,b)
    bits=(v[:,:,None]>>np.arange(b//64,dtype='u1'))&1
    return np.packbits(bits.reshape(len(v),-1),axis=1,bitorder='little')


def unpack_scalar(wire):
    b=wire.shape[1]
    assert b in QUANTIZED and wire.dtype==np.uint8
    bits=np.unpackbits(wire,axis=1,bitorder='little').reshape(-1,512,b//64)
    v=bits@(1<<np.arange(b//64))
    return (2*(v//2)+1)*np.where(v%2,1.,-1.)


def write(kind,parent,books,projection):
    assert parent.shape==(LAYERS,512) and parent.dtype==np.dtype('<f2') and np.isfinite(parent).all()
    b=size(kind)
    if kind=='Half':
        return np.ascontiguousarray(parent).view('u1')
    x=codec.normalize(parent.astype('f8'))
    if kind.startswith('Fit'):
        ids=codec.nearest(codec.partition(x,b*2//3),books[b]).T
        return codec.pack(ids)
    if kind.startswith('Sign'):
        return codec.signs(x,projection,b*8)
    return pack_scalar(x,b)


def decode(kind,message,books):
    assert message.shape==(len(message),size(kind)) and message.dtype==np.uint8
    if kind=='Half':
        return np.ascontiguousarray(message).view('<f2')
    if kind.startswith('Fit'):
        return codec.read(message,books[size(kind)])[0]
    return codec.normalize(unpack_scalar(message))


def scores(kind,wire,ids,q,books):
    """Gather only visited packets. Share repeated decodes within 16 simultaneous queries."""
    if kind.startswith('Sign'):
        assert q.dtype==np.uint8 and wire.shape[1]==q.shape[1]
        different=np.bitwise_count(q[:,None,:]^wire[ids]).sum(2,dtype='i4')
        return wire.shape[1]*8-different
    out=np.empty(ids.shape,'f8')
    for i in range(0,len(ids),16):
        chunk=slice(i,i+16)
        chosen,where=np.unique(ids[chunk],return_inverse=True)
        selected=decode(kind,wire[chosen],books)
        z=selected[where.reshape(ids[chunk].shape)]
        out[chunk]=np.einsum('ij,ikj->ik',q[chunk],z)
    assert np.isfinite(out).all()
    return out


def route(kind,wire,queries,parents,leaves,books,projection,beam):
    """The caller supplies bytes for queries, interior nodes and leaves. No labels or scores."""
    b=size(kind)
    assert wire.shape==(LAYERS,b) and wire.dtype==np.uint8
    assert queries.dtype==leaves.dtype==np.uint8 and leaves.shape==(384,48)
    assert parents.shape==(128,3) and beam in BEAMS
    q=decode('Fit48',queries,books)
    address=codec.signs(q,projection,8*b) if kind.startswith('Sign') else q
    best=np.ones((len(q),1),dtype='<i2')
    visits=[]
    for _ in range(LEVELS):
        child=(2*best[...,None]+np.arange(2,dtype='<i2')).reshape(len(q),-1)
        values=scores(kind,wire,child-2,address,books)
        top=np.argsort(-values,kind='stable',axis=1)[:,:beam]
        best=np.take_along_axis(child,top,axis=1)
        visits.append(child)
    ids=parents[best-128].reshape(len(q),3*beam)
    sim=scores('Fit48',leaves,ids,q,books)
    return np.column_stack(visits),ids,sim


def occupied(leaves):
    """A per-field list from packed leaf IDs. This step is offline."""
    codes=codec.unpack(leaves)
    return [np.unique(field).astype('<u2') for field in codes.T]


def scan(queries,leaves,dictionary,entries=None):
    """Exact full search via inner products, with all or only occupied cells projected."""
    assert dictionary.shape==(32,4096,16)
    q=codec.read(queries,dictionary)[0].reshape(-1,32,16)
    codes=codec.unpack(leaves)
    scores=np.zeros((len(q),len(leaves)))
    norms=np.zeros(len(leaves))
    # Process one field at a time. Squared norms are shared between queries.
    scratch=np.empty((len(q),4096))
    lengths=np.empty(4096)
    for j,field in enumerate(dictionary):
        occupied_ids=np.arange(4096) if entries is None else entries[j]
        vectors=field[occupied_ids].astype('f8')
        scratch[:,occupied_ids]=q[:,j]@vectors.T
        lengths[occupied_ids]=(vectors*vectors).sum(1)
        assert np.isin(codes[:,j],occupied_ids).all()
        scores+=scratch[:,codes[:,j]]
        norms+=lengths[codes[:,j]]
    assert norms.min()>0 and np.isfinite(scores).all()
    return scores/np.sqrt(norms)
