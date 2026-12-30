"""F282. Exact records with a shared vocabulary and a conditional greedy reader."""
import heapq
import struct

import numpy as np

HEADER = struct.Struct('>4sBBBBII')
DIRECT,RADIX,HUFFMAN,REPAIR,SWITCH = range(1,6)


def lengths(counts):
    """Add one per ID. Break equal-weight ties by the smallest descendant ID."""
    heap = [(int(n)+1,i,[i]) for i,n in enumerate(counts)]
    heapq.heapify(heap)
    depths = bytearray(len(counts))
    while len(heap)>1:
        a,i,x = heapq.heappop(heap)
        b,j,y = heapq.heappop(heap)
        group = x+y
        for k in group:
            depths[k] += 1
        heapq.heappush(heap,(a+b,min(i,j),group))
    return bytes(depths)


def canonical(book):
    assert len(book)>1 and min(book)>0
    code = last = 0
    table = [None]*len(book)
    for width,i in sorted((n,i) for i,n in enumerate(book)):
        code <<= width-last
        table[i] = (code,width)
        code += 1
        last = width
    assert code==1<<last
    return table


def bits(items):
    value = count = 0
    for v,k in items:
        assert 0<=int(v)<1<<k
        value = (value<<k)|int(v)
        count += k
    return (value<<(-count%8)).to_bytes((count+7)//8,'big')


def pack14(ids):
    return bits((i,14) for i in ids)


def integer(ids):
    v = 0
    for i in ids:
        v = v*10000+int(i)
    return v.to_bytes(107,'big')


def patch(packet,pred,truth):
    mismatch = pred!=truth
    mask = np.packbits(mismatch,bitorder='big')
    return bytes(packet)+mask.tobytes()+pack14(truth[mismatch])


def encode(ids,kind,reader=0,packets=None,pred=None,book=b''):
    n = len(ids)
    assert n>0 and ids.shape==(n,64) and 0<=ids.min()<=ids.max()<10000
    width = 0
    rows,flags = [],[]
    assert bool(book)==(kind==HUFFMAN)
    if kind in (DIRECT,RADIX):
        rows = [(pack14 if kind==DIRECT else integer)(row) for row in ids]
    elif kind==HUFFMAN:
        assert len(book)==10000
        table = canonical(book)
        rows = [bits(table[i] for i in row) for row in ids]
    else:
        assert kind in (REPAIR,SWITCH) and reader>0
        width = packets.shape[1]
        assert packets.shape==(n,width) and packets.dtype==np.uint8 and pred.shape==ids.shape
        for wire,p,y in zip(packets,pred,ids,strict=True):
            row = patch(wire,p,y)
            if kind==SWITCH:
                flags.append((len(row)>=112,1))
                if len(row)>=112:
                    row = pack14(y)
            rows.append(row)
    assert bool(width)==bool(reader)
    head = HEADER.pack(b'R282',1,kind,reader,64,n,width)
    index = b''
    if kind>=HUFFMAN:
        ends = np.cumsum([0]+list(map(len,rows)))
        assert ends[-1] < 2**32
        index = ends.astype('>u4').tobytes()
    return head+book+bits(flags)+index+b''.join(rows)


def take14(data,n):
    assert len(data)==(14*n+7)//8
    v = int.from_bytes(data,'big')
    pad = -14*n%8
    assert v & ((1<<pad)-1)==0
    return [(v>>(pad+14*k))&16383 for k in reversed(range(n))]


def uninteger(data):
    v = int.from_bytes(data,'big')
    row = []
    for _ in range(64):
        v,i = divmod(v,10000)
        row.append(i)
    assert v==0
    return row[::-1]


def unhuffman(data,table):
    v = int.from_bytes(data,'big')
    left = 8*len(data)
    row = []
    for _ in range(64):
        c = k = 0
        while (c,k) not in table:
            assert left>0
            left -= 1
            c = 2*c+((v>>left)&1)
            k += 1
        row.append(table[c,k])
    assert left<8 and v & ((1<<left)-1)==0
    return row


def decode(blob,bank):
    """The bank emulates the fixed reader. Lookups never receive row numbers."""
    magic,version,kind,reader,k,n,width = HEADER.unpack_from(blob)
    assert (magic,version,k)==(b'R282',1,64) and n>0 and 1<=kind<=5
    assert bool(reader)==bool(width)==(kind in (REPAIR,SWITCH))
    pos = HEADER.size
    if kind==HUFFMAN:
        book = blob[pos:pos+10000]
        assert len(book)==10000
        table = {key:i for i,key in enumerate(canonical(book))}
        pos += len(book)
    if kind==SWITCH:
        size = (n+7)//8
        flags = np.unpackbits(np.frombuffer(blob[pos:pos+size],dtype='u1'),bitorder='big')
        assert len(flags)>=n and not flags[n:].any()
        pos += size
    if kind>=HUFFMAN:
        offsets = np.frombuffer(blob,dtype='>u4',count=n+1,offset=pos).tolist()
        pos += 4*(n+1)
    else:
        offsets = [i*(107 if kind==RADIX else 112) for i in range(n+1)]
    assert offsets[0]==0 and offsets[-1]==len(blob)-pos
    restored = []
    for j,(a,b) in enumerate(zip(offsets,offsets[1:])):
        assert a<b
        row = blob[pos+a:pos+b]
        if kind==DIRECT or (kind==SWITCH and flags[j]):
            y = take14(row,64)
        elif kind==RADIX:
            y = uninteger(row)
        elif kind==HUFFMAN:
            y = unhuffman(row,table)
        else:
            assert len(row)>=width+8 and (kind!=SWITCH or len(row)<112)
            y = list(bank[reader][row[:width]])
            mask = np.unpackbits(np.frombuffer(row[width:width+8],dtype='u1'),bitorder='big')
            bad = np.flatnonzero(mask)
            for i,v in zip(bad,take14(row[width+8:],len(bad)),strict=True):
                y[i] = v
        assert len(y)==64 and 0<=min(y)<=max(y)<10000
        restored.append(y)
    return np.array(restored,dtype='<u2')
