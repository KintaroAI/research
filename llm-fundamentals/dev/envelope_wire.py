"""F463. Fixed-stride big-endian records. The reader needs only the bytes and format."""
import numpy as np

import repair_wire as exact

HARD = ('JointBit','MeanBit','Random')
FLOAT = 'Soft'
DIRECT = dict(Raw14=14,Raw16=16,Raw62=62,RawSwap=62,RareLiteral=16,Rare=16,Tail=16)
STRIDE = {k:(14*n+7)//8 for k,n in DIRECT.items()}|dict.fromkeys(HARD,28)|dict(Soft=81,Huffman=28)


def emit(kind,history,code=None):
    n = len(history)
    assert history.shape==(n,62) and history.min()>=0 and history.max()<10000
    tail = history[:,-14:]
    if kind in HARD:
        assert code.shape==(n,28) and (np.abs(code)==1).all()
        pair = (code.reshape(n,2,14)>0) @ (1<<np.arange(13,-1,-1))
        rows = np.column_stack([pair,tail])
    elif kind==FLOAT:
        assert code.shape==(n,28) and np.isfinite(code).all() and (np.abs(code)<=1).all()
        return b''.join(v.tobytes()+exact.pack14(t) for v,t in
                        zip(code.astype('>f2'),tail,strict=True))
    elif kind in ('Rare','RareLiteral','Tail'):
        assert code.shape==(n,2) and code.min()>=0 and code.max()<10000
        rows = np.column_stack([code,tail])
    elif kind=='RawSwap':
        rows = np.column_stack([np.roll(history[:,:48],n//2,axis=0),tail])
    else:
        assert kind in DIRECT and code is None
        rows = history[:,-DIRECT[kind]:]
    return b''.join(map(exact.pack14,rows))


def parse(kind,data,n):
    stride = STRIDE[kind]
    assert len(data)==stride*n and n>0
    records = (data[i:i+stride] for i in range(0,len(data),stride))
    if kind==FLOAT:
        a,b = zip(*[(np.frombuffer(row[:56],dtype='>f2'),exact.take14(row[56:],14))
                    for row in records])
        code = np.array(a,dtype='f2')
        assert np.isfinite(code).all() and (np.abs(code)<=1).all()
        ids = np.array(b,dtype='u2')
    else:
        count = 16 if kind in HARD else DIRECT[kind]
        ids = np.array([exact.take14(row,count) for row in records],dtype='u2')
        if kind in HARD:
            signs = (ids[:,:2,None]>>np.arange(13,-1,-1))&1
            code = (2*signs-1).reshape(n,28).astype('i1')
            ids = ids[:,2:]
        else:
            code = None
            if kind in ('Rare','Tail'):
                code,ids = ids[:,:2],ids[:,2:]
                assert code.max()<10000
    assert ids.max()<10000
    return code,ids


def keywords(x,frequencies):
    """Pick a minimum-count token and a distinct runner-up, ties going to the latest."""
    assert x.shape[1]==48
    rev = x[:,::-1]
    counts = frequencies[rev]
    a = counts.argmin(1)
    j = np.arange(len(x))
    counts[rev==rev[j,a,None]] = frequencies.max()+1
    b = counts.argmin(1)
    b = np.where(counts[j,b]>frequencies.max(),1,b)
    positions = np.sort(47-np.column_stack([a,b]),axis=1)
    assert (positions[:,0]<positions[:,1]).all()
    return np.take_along_axis(x,positions,1)


def huffman(history,book):
    table = exact.canonical(book)
    def pack(row):
        stream = []
        used = 6
        for i in reversed(row):
            value,count = table[i]
            if used+count>224:
                break
            stream.append((value,count))
            used += count
        return exact.bits([(len(stream),6),*reversed(stream),(0,224-used)])
    assert history.shape[1]==62
    return b''.join(map(pack,history))


def suffixes(data,n,book):
    assert len(data)==n*28
    codes = {v:k for k,v in enumerate(exact.canonical(book))}
    longest = max(book)
    def read(row):
        v = int.from_bytes(row,'big')
        count = v>>218
        assert 0<count<=62
        left = 218
        ids = []
        for _ in range(count):
            value = width = 0
            while (value,width) not in codes:
                assert left>0 and width<longest
                left -= 1
                value = (value<<1)|((v>>left)&1)
                width += 1
            ids.append(codes[value,width])
        assert v&((1<<left)-1)==0
        return ids
    return [read(data[i:i+28]) for i in range(0,len(data),28)]


def file(path,payload,verify):
    if not verify:
        with path.open('xb') as f:
            f.write(payload)
    saved = path.read_bytes()
    assert saved==payload
    return saved
