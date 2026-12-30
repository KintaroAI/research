"""F286. Fixed-rate search keys. The reader needs only a packet and its group tables."""
import numpy as np

GROUPS = (2,8,32)
K = 4096
STEPS = 8


def normalize(x):
    norms = np.linalg.norm(x,axis=1,keepdims=True)
    assert np.isfinite(norms).all() and norms.min()>0
    return x/norms


def values(packet):
    assert packet.dtype==np.uint8 and packet.shape==(len(packet),1024)
    a = np.ascontiguousarray(packet).view('<f2').astype('f8')
    assert np.isfinite(a).all() and np.max(abs(np.linalg.norm(a.reshape(-1,256),axis=1)-1))<.001
    return a


def pack(ids):
    """The first ID occupies the low twelve bits. Keep the two slot boundaries."""
    n,m = ids.shape
    assert m in GROUPS and ids.min()>=0 and ids.max()<K
    v = ids.astype('u4')
    w = v[:,::2]+(v[:,1::2]<<12)
    return (w[...,None] >> np.array([0,8,16],dtype='u4')).astype('u1').reshape(n,3*m//2)


def unpack(packet):
    assert packet.dtype==np.uint8 and packet.shape[1] in (3,12,48)
    x = packet.reshape(len(packet),-1,3) @ np.array([1,256,65536],dtype='u4')
    return np.stack((x%K,x//K),axis=-1).reshape(len(packet),-1)


def read(packet,book=None):
    """A sign sketch compares in bit space. Product codes recover a single 512-vector."""
    if book is None:
        symbols = np.unpackbits(packet,axis=1,bitorder='little')
        return normalize(2.*symbols-1),symbols
    ids = unpack(packet)
    m = ids.shape[1]
    assert book.shape==(m,K,512//m) and book.dtype==np.dtype('<f2')
    x = book[np.arange(m),ids].astype('f8').reshape(len(ids),512)
    return normalize(x),ids


def projection():
    return np.random.default_rng(2864).standard_normal((512,384)).astype('<f4')


def signs(x,projection,bits):
    assert bits in (24,96,384)
    dots = x.astype('f8') @ projection[:,:bits].astype('f8')
    return np.packbits(dots>=0,axis=1,bitorder='little')


def partition(x,m):
    assert m in GROUPS and x.shape[1]==512
    return np.ascontiguousarray(x.reshape(len(x),m,-1).transpose(1,0,2))


def initial(parts,k=K):
    rng = np.random.default_rng(2863+len(parts))
    return np.stack([a[rng.choice(len(a),k,replace=False)] for a in parts])


def nearest(parts,book):
    """CPU deployment uses FP64, including when the stored centers have just 16 bits."""
    m,n,d = parts.shape
    assert book.shape[0]==m and book.shape[2]==d and book.shape[1]<=K
    result = np.empty((m,n),dtype='<u2')
    for i,(x,c) in enumerate(zip(parts,book,strict=True)):
        c = c.astype('f8')
        bias = .5*(c*c).sum(1)
        for j in range(0,n,512):
            sim = x[j:j+512].astype('f8') @ c.T
            sim -= bias
            result[i,j:j+512] = sim.argmax(1)
    return result


def nearest_gpu(parts,book):
    """Only for fitting. Limit the temporary score matrix to about 128 MiB."""
    import torch
    x,c = [torch.as_tensor(v,device='cuda',dtype=torch.float32) for v in (parts,book)]
    block = max(1,(2**25)//(len(c)*c.shape[1]))
    bias = .5*c.square().sum(2,keepdim=True).transpose(1,2)
    z = [torch.bmm(u,c.transpose(1,2)).sub_(bias).argmax(2) for u in x.split(block,dim=1)]
    return torch.cat(z,dim=1).cpu().numpy().astype('<u2')


def update(parts,book,ids):
    """Ordered CPU accumulation avoids concurrent FP32 writes into a shared centroid."""
    new = book.copy()
    dist = 0.
    for i,(x,c,y) in enumerate(zip(parts,book,ids,strict=True)):
        delta = x.astype('f8')-c[y]
        dist += (delta*delta).sum()
        size = np.bincount(y,minlength=len(c))
        active = size>0
        total = np.stack([np.bincount(y,weights=v,minlength=len(c)) for v in x.T],axis=1)
        new[i,active] = total[active]/size[active,None]
    assert np.isfinite(new).all()
    return new,float(dist/parts.shape[1])


def train(x,m):
    """No labels, paired fields, test rows or validation judgments enter this function."""
    parts = partition(x.astype('f4'),m)
    book = sample = initial(parts)
    trace,costs = [],[]
    for _ in range(STEPS):
        assigned = nearest_gpu(parts,book)
        book,error = update(parts,book,assigned)
        trace.append(assigned)
        costs.append(error)
    return dict(Sample=sample.astype('<f2'),Fit=book.astype('<f2')),np.stack(trace),costs
