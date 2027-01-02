"""F663. Signed six-bit passage keys with one float32 scale per record.

Four adjacent coordinates fill three bytes, least-significant bit first.
The six-bit field 0b100000 (-32) is reserved. Graph operations use the
decoded float32 vectors, normalized using a float64 norm before the cast.
Running this module directly exercises synthetic fixtures only.
"""
from time import perf_counter

import numpy as np

from .audit import require,save
from .graph_index import WIDTH


PACKED = 3*WIDTH//4
STRIDE = PACKED+4
BLOCK = 4096


def _matrix(x):
    require(x.dtype==np.float32 and x.ndim==2 and x.shape[1]==WIDTH and
            len(x)>0 and np.isfinite(x).all(),"expected finite float32 passage vectors")


def _payload(data):
    require(data.keys()=={"values","scale"},"unexpected six-bit fields")
    v,s = data["values"],data["scale"]
    require(v.dtype==np.uint8 and v.ndim==2 and len(v)>0 and v.shape[1]==PACKED and
            s.dtype==np.float32 and s.shape==(len(v),) and np.isfinite(s).all() and
            (s>0).all(),"six-bit payload")
    return v,s


def pack(q):
    require(q.ndim==2 and q.shape[1]==WIDTH and q.dtype==np.int8 and len(q)>0 and
            q.min()>=-31 and q.max()<=31,"six-bit coordinate")
    u = q.view(np.uint8)&63
    a,b,c,d = (u[:,j::4] for j in range(4))
    v = np.empty((len(q),PACKED),np.uint8)
    v[:,0::3] = a | (b<<6)
    v[:,1::3] = (b>>2) | (c<<4)
    v[:,2::3] = (c>>4) | (d<<2)
    return v


def unpack(v):
    require(v.ndim==2 and v.shape[1]==PACKED and v.dtype==np.uint8 and len(v)>0,"packed bytes")
    a,b,c = (v[:,j::3] for j in range(3))
    q = np.empty((len(v),WIDTH),np.uint8)
    q[:,0::4] = a&63
    q[:,1::4] = (a>>6) | ((b&15)<<2)
    q[:,2::4] = (b>>4) | ((c&3)<<4)
    q[:,3::4] = c>>2
    require(not np.any(q==32),"reserved six-bit code")
    return (q^32).astype(np.int8)-np.int8(32)


def encode(x):
    """Round the float32 ratio to the nearest even integer at exact half steps."""
    _matrix(x)
    maximum = np.abs(x).max(1)
    scale = maximum/np.float32(31)
    scale[maximum==0] = 1
    require((scale>0).all(),"scale underflow")
    q = np.rint(x/scale[:,None]).clip(-31,31).astype(np.int8)
    return dict(values=pack(q),scale=scale)


def decode(payload):
    values,scale = _payload(payload)
    with np.errstate(over="ignore"):
        x = np.multiply(unpack(values),scale[:,None],dtype=np.float32)
    _matrix(x)
    y = x.astype(np.float64)
    norm = np.sqrt(np.square(y).sum(axis=1,keepdims=True))
    return (y/np.where(norm>0,norm,1.)).astype(np.float32)


def _signed(values):
    """Independent of pack/unpack. Interpret successive bits with signed weights."""
    bits = np.unpackbits(values,axis=1,bitorder="little").reshape(len(values),WIDTH,6)
    q = bits @ np.array([1,2,4,8,16,-32],np.int16)
    require(q.min()>=-31,"reserved six-bit field")
    return q


def independent(payload,raw=None):
    """Check stored codes against input if supplied and independently reconstruct."""
    values,scale = _payload(payload)
    q = _signed(values)
    if raw is not None:
        _matrix(raw)
        expected = np.max(np.abs(raw),axis=-1)/np.float32(31)
        expected[np.all(raw==0,axis=1)] = 1
        require(np.array_equal(expected,scale) and np.array_equal(q,
                np.round(raw/expected[:,None]).clip(-31,31)),"six-bit source or rounding")
    with np.errstate(over="ignore"):
        x = (q.astype(np.float32)*scale.reshape(-1,1)).astype(np.float64)
    require(np.isfinite(x).all(),"invalid reconstructed values")
    d = np.linalg.norm(x,axis=1)
    d[d==0] = 1.
    return (x/d[:,None]).astype(np.float32)


def _layout(payload):
    values,scale = _payload(payload)
    return np.column_stack((np.ascontiguousarray(scale).view(np.uint8).reshape(-1,4),values))


def _summary(out,x,y,stored):
    cos = np.einsum("ij,ij->i",x,y,dtype=np.float64)
    require(stored.shape==(len(x),STRIDE) and np.isfinite(cos).all(),"payload accounting")
    _,counts = np.unique(stored.view(f"V{STRIDE}"),return_counts=True)
    return dict(raw_bytes=x.nbytes,bytes=stored.nbytes,file_bytes=(out/"six.npz").stat().st_size,
                distinct=len(counts),largest=int(counts.max()),minimum=float(cos.min()),
                median=float(np.median(cos)),mean=float(cos.mean()))


def verify(out,x,saved):
    """Audit every scale, signed field and normalized float32 bit in 1,024-row blocks."""
    keys = np.load(out/"keys.npy",allow_pickle=False,mmap_mode="r")
    with np.load(out/"six.npz",allow_pickle=False) as data:
        payload = dict(data)
    stored = _layout(payload)
    require(keys.shape==x.shape==(len(stored),WIDTH) and keys.dtype==np.float32 and
            keys.flags.c_contiguous,"six-bit archive dimensions")
    for i in range(0,len(x),1024):
        s = slice(i,i+1024)
        alt = independent({k:v[s] for k,v in payload.items()},x[s])
        require(alt.tobytes()==keys[s].tobytes(),(i,"six-bit decode drift"))
    report = _summary(out,x,keys,stored)
    require(all(saved[k]==v for k,v in report.items()) and saved["seconds"]>0,"codec report")
    return keys,stored


def prepare(out,x):
    """Write six.npz and keys.npy, with F658-compatible summary fields in codec.json."""
    _matrix(x)
    require(all(not (out/f).exists() for f in ("six.npz","keys.npy","codec.json")),
            "fresh six-bit files required")
    start = perf_counter()
    values = np.empty((len(x),PACKED),np.uint8)
    scale = np.empty(len(x),np.float32)
    for i in range(0,len(x),BLOCK):
        s = slice(i,i+BLOCK)
        row = encode(x[s])
        values[s],scale[s] = row["values"],row["scale"]
    np.savez(out/"six.npz",values=values,scale=scale)
    del values,scale
    with np.load(out/"six.npz",allow_pickle=False) as data:
        payload = dict(data)
    keys = np.lib.format.open_memmap(out/"keys.npy",mode="w+",dtype=np.float32,shape=x.shape)
    for i in range(0,len(x),BLOCK):
        s = slice(i,i+BLOCK)
        keys[s] = decode({k:v[s] for k,v in payload.items()})
    keys.flush()
    elapsed = perf_counter()-start
    report = dict(**_summary(out,x,keys,_layout(payload)),seconds=elapsed)
    del keys,payload
    checked,_ = verify(out,x,report)
    save(out/"codec.json",report)
    print("six-bit keys",report,flush=True)
    return checked


def fixtures():
    # Cover every adjacent pair of legal codes in every orientation. A scalar
    # little-endian writer checks the production bit shifts byte for byte.
    codes = range(-31,32)
    groups = [(a,b,a,b) for a in codes for b in codes]
    want = b"".join(sum((v&63)<<(6*i) for i,v in enumerate(g)).to_bytes(3,"little")
                    for g in groups)
    signed = np.resize(np.array(groups,np.int8),((len(groups)+191)//192,WIDTH))
    bits = pack(signed)
    require(bits.tobytes()[:len(want)]==want and np.array_equal(unpack(bits),signed)
            and np.array_equal(_signed(bits),signed),"adjacent code round trip")
    rng = np.random.default_rng(663)
    x = rng.standard_normal((37,WIDTH),dtype=np.float32)
    x /= np.linalg.norm(x,axis=1,keepdims=True)
    x[0] = 0
    x[1] = 0
    x[1,0] = 31
    x[1,1:13] = np.arange(12,dtype=np.float32)-5.5
    x[2] = -x[1]
    payload = encode(x)
    q = unpack(payload["values"])
    require(q[1,1:13].tolist()==[-6,-4,-4,-2,-2,0,0,2,2,4,4,6] and
            np.array_equal(q[1],-q[2]) and payload["scale"][0]==1,"round-to-even")
    y = decode(payload)
    require(y.tobytes()==independent(payload,x).tobytes() and not y[0].any() and
            np.all(np.abs(np.linalg.norm(y[1:],axis=1)-1)<1.e-5) and
            _layout(payload).nbytes==len(x)*580,"reconstruction or size")
    perm = rng.permutation(len(x))
    other = encode(x[perm])
    require(all(np.array_equal(v[perm],other[k]) for k,v in payload.items()) and
            np.array_equal(y[perm],decode(other)),"row dependence")
    invalid = []
    for j in range(4):
        v = np.zeros((1,PACKED),np.uint8)
        v[0,:3] = np.frombuffer((32<<(6*j)).to_bytes(3,"little"),np.uint8)
        invalid.append(dict(values=v,scale=np.ones(1,np.float32)))
    row = payload["values"][:1]
    invalid.extend(dict(values=row,scale=np.array([v],np.float32)) for v in (0,-1,np.nan))
    invalid.append(dict(values=row[:,:-1],scale=np.ones(1,np.float32)))
    for i,bad in enumerate(invalid):
        for reader in (decode,independent):
            try:
                reader(bad)
            except ValueError:
                continue
            raise ValueError((i,"invalid six-bit data accepted"))
    return dict(codes=len(codes),offsets=4,pairs=len(groups),ties=12,rows=len(x),invalid=len(invalid))


if __name__=="__main__":
    print(fixtures())
