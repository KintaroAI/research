"""F357. Scalar messages and independent training-unigram Huffman, deflate and literal records."""
import heapq
import zlib

import numpy as np
import torch

from subword_codec import unit

RANGES = {3:2.125,4:2.75}


def symbols(x,bits):
    k = (1<<bits)-1
    v = (x.detach().double()*(16/RANGES[bits])).clamp(-1,1)
    return ((v+1)*(k/2)+.5).floor().to(torch.uint8)


def inverse(q,bits):
    k = (1<<bits)-1
    return unit((q.float()*2-k)*(RANGES[bits]/(16*k))).half().float()


def channel(x,bits):
    if bits==16:
        return x
    return inverse(symbols(x,bits),bits)+(x-x.detach())


def pack(x,bits):
    """512 scalar fields per root. Least significant bit first, no padding."""
    assert x.shape[1:]==(2,256) and torch.isfinite(x).all()
    if bits==16:
        return np.ascontiguousarray(x.detach().cpu().numpy(),dtype='<f2').view('u1').reshape(len(x),1024)
    q = symbols(x,bits).cpu().numpy().reshape(len(x),-1)
    return np.packbits(((q[...,None]>>np.arange(bits))&1).reshape(len(x),-1),axis=1,bitorder='little')


def unpack(packet,bits,device):
    assert packet.shape==(len(packet),bits*64) and packet.dtype==np.uint8
    if bits==16:
        x = packet.view('<f2').reshape(-1,2,256).astype('f4')
        return torch.as_tensor(x,device=device)
    # Assemble each group of eight symbols from three or four bytes.
    byte = np.ascontiguousarray(packet).reshape(-1,64,bits).astype('<u4')
    values = (byte<<np.arange(0,bits*8,8,dtype='<u4')).sum(-1,dtype='<u4')
    codes = (values[...,None]>>np.arange(0,8*bits,bits,dtype='<u4'))&((1<<bits)-1)
    return inverse(torch.as_tensor(codes.reshape(-1,2,256).astype('u1'),device=device),bits)


def lengths(frequencies):
    """One code for every vocabulary ID, including IDs absent from training."""
    assert len(frequencies)>1 and all(x>=0 for x in frequencies)
    tree = [(max(1,int(count)),i,[i]) for i,count in enumerate(frequencies)]
    heapq.heapify(tree)
    result = [0]*len(tree)
    order = len(tree)
    while len(tree)>1:
        left,_,a = heapq.heappop(tree)
        right,_,b = heapq.heappop(tree)
        for x in a+b:
            result[x] += 1
        heapq.heappush(tree,(left+right,order,a+b))
        order += 1
    return bytes(result)


def codes(book):
    table = [None]*len(book)
    value,previous = 0,0
    for token in sorted(range(len(book)),key=lambda j:(book[j],j)):
        width = book[token]
        value <<= width-previous
        assert 0<=value<(1<<width) and width>0
        table[token] = format(value,f'0{width}b')
        value += 1
        previous = width
    assert value==1<<previous
    return table


def frame(packet):
    return len(packet).to_bytes(2,'little')+packet


def literal(ids,frequencies):
    """Each variable length record includes framing."""
    assert ids.ndim==2 and ids.shape[1]==256 and 0<=ids.min() and ids.max()<len(frequencies)<=16384
    book = lengths(frequencies)
    table = codes(book)
    huff,deflate = bytearray(book),bytearray()
    sizes = []
    for row in ids:
        text = ''.join(table[int(j)] for j in row)
        text += '0'*(-len(text)%8)
        encoded = frame(int(text,2).to_bytes(len(text)//8,'big'))
        writer = zlib.compressobj(level=9,wbits=15,strategy=zlib.Z_FIXED)
        raw = np.asarray(row,dtype='<u2').tobytes()
        block = frame(writer.compress(raw)+writer.flush())
        huff.extend(encoded)
        deflate.extend(block)
        sizes.append([len(encoded),len(block)])
    binary = np.packbits(((ids[:,:,None]>>np.arange(14))&1).reshape(len(ids),-1),axis=1,bitorder='little')
    return dict(literal=binary.tobytes(),huffman=bytes(huff),deflate=bytes(deflate)),sizes


def records(data,n):
    pos = 0
    for _ in range(n):
        assert pos+2<=len(data)
        count = int.from_bytes(data[pos:pos+2],'little')
        pos += 2
        assert count>0 and pos+count<=len(data)
        yield data[pos:pos+count]
        pos += count
    assert pos==len(data)


def restore(raw,n,vocab):
    """Decode 256 IDs per passage without seeing training counts or source text."""
    decoder = {x:i for i,x in enumerate(codes(raw['huffman'][:vocab]))}
    words = []
    for packet in records(raw['huffman'][vocab:],n):
        buffer,values = '',[]
        text = ''.join(format(x,'08b') for x in packet)
        for i,bit in enumerate(text):
            buffer+=bit
            if buffer in decoder:
                values.append(decoder[buffer])
                buffer = ''
                if len(values)==256:
                    assert len(text)-i<=8 and not text[i+1:].strip('0')
                    break
        assert len(values)==256 and not buffer
        words.append(values)
    compressed = []
    for packet in records(raw['deflate'],n):
        obj = zlib.decompressobj()
        literal = obj.decompress(packet)+obj.flush()
        assert obj.eof and not obj.unused_data and len(literal)==512
        compressed.append(np.frombuffer(literal,dtype='<u2'))
    assert len(raw['literal'])==n*448
    unpacked = []
    for row in np.frombuffer(raw['literal'],dtype='u1').reshape(n,448):
        value = int.from_bytes(row.tobytes(),'little')
        unpacked.append([(value>>(14*i))&16383 for i in range(256)])
    return dict(huffman=np.asarray(words),deflate=np.asarray(compressed),literal=np.asarray(unpacked))
