"""F469. Store and read each binary tree edge before using it."""
import numpy as np
import torch

import envelope_io as io
import envelope_wire as wire
import repair_wire as exact
import subword_chain as chain
from subword_common import digest


def pack(signs):
    assert signs.ndim==3 and signs.shape[1:] in ((2,28),(4,28))
    assert (np.abs(signs)==1).all()
    return np.packbits((signs>0).reshape(len(signs),-1),axis=1).tobytes()


def unpack(data,n,count):
    assert count in (2,4) and len(data)==n*28*count//8
    bits = np.unpackbits(np.frombuffer(data,dtype='u1')).reshape(n,count,28)
    return 2*bits.astype('i1')-1


def edge(out,name,signs,verify,records):
    original = signs.char().cpu().numpy()
    assert torch.equal(signs,signs.char().float())
    path = out/(name+'.bin')
    payload = wire.file(path,pack(original),verify)
    n,count = signs.shape[:2]
    decoded = unpack(payload,n,count)
    np.testing.assert_array_equal(decoded,original)
    records[name] = dict(sha=digest(path),size=len(payload),stride=len(payload)//n,arity=count)
    return torch.as_tensor(decoded,device=signs.device,dtype=torch.float32)


def swap(pair,kind):
    assert pair.shape[1]==2
    if kind=='Swap':
        altered = pair.clone()
        altered[:,0] = pair[:,0].roll(len(pair)//2,0)
        assert torch.equal(altered[:,1],pair[:,1])
        return altered
    assert kind=='Reverse'
    return pair.flip(1)


def messages(layer,x):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return torch.cat([layer(v) for v in x.split(256)])


@torch.no_grad()
def merge(model,bank,archive):
    """Produce intact and intervention roots using only the locally available inputs."""
    name = model.kind
    if name=='Direct':
        latest = bank[:,2:]
        yield 'Direct2',messages(model.direct,latest)
        yield 'Direct2Swap',messages(model.direct,swap(latest,'Swap'))
        return
    leaves = archive(name+'Leaves',messages(model.leaf_codes,bank))
    yield name+'1',leaves[:,-1]
    left = messages(model.merge,leaves[:,:2])
    right = messages(model.merge,leaves[:,2:])
    branches = archive(name+'Branches',torch.stack([left,right],1))
    yield name+'2',branches[:,1]
    yield name+'4',messages(model.merge,branches)
    for tag in ('Swap','Reverse'):
        yield name+'2'+tag,messages(model.merge,swap(leaves[:,2:],tag))
        yield name+'4'+tag,messages(model.merge,swap(branches,tag))


def root(out,name,model,lm,history,target,code,verify,records):
    assert (code.abs()==1).all()
    field = code.char().cpu().numpy()
    payload = wire.emit('JointBit',history,field)
    blob,meta = io.emit(out,name,'JointBit',payload,len(history),verify)
    io.check_packet('JointBit',blob,history,field)
    reloaded,_ = wire.parse('JointBit',blob,len(history))
    meta['distinct'] = int(len(np.unique(reloaded,axis=0)))
    records[name] = meta
    return io.fixed(lm,model,'JointBit',blob,target)


def raw(out,name,history,lm,target,verify,records):
    n,size = history.shape
    path = out/(name+'.bin')
    stride = (14*size+7)//8
    payload = wire.file(path,b''.join(map(exact.pack14,history)),verify)
    assert len(payload)==stride*n
    decoded = [exact.take14(payload[i:i+stride],size) for i in range(0,len(payload),stride)]
    np.testing.assert_array_equal(decoded,history)
    records[name] = dict(size=len(payload),sha=digest(path),stride=stride,positions=size)
    prefix = lm.table(io.numbers(decoded))
    chain.causal(lm,prefix[:256],target[:256])
    return chain.query(lm,prefix,target)


def huffman(out,name,history,book,lm,target,verify,records):
    assert min(book)>=4 and target.shape==(len(history),8)
    data,meta = io.emit(out,name,'Huffman',wire.huffman(history,book),len(history),verify)
    values = wire.suffixes(data,len(history),book)
    assert all(x==h[-len(x):].tolist() for x,h in zip(values,history,strict=True))
    sizes = np.array(list(map(len,values)))
    records[name] = dict(**meta,positions=float(sizes.mean()))
    cost = np.empty((len(history),8))
    total = {}
    for k in np.unique(sizes):
        loc = np.flatnonzero(sizes==k)
        source = io.numbers([values[i] for i in loc])
        sample,prices = chain.query(lm,lm.table(source),target[io.numbers(loc)])
        cost[loc] = prices
        for label,t in sample.items():
            first = label=='direct_sample'
            count = 2 if first else len(history)
            if label not in total:
                total[label] = np.empty((count,*t.shape[1:]),dtype=t.dtype)
            idx = loc[loc<count]
            total[label][idx] = t[:len(idx)]
    return total,cost


def changed(out,panel,methods,n):
    def parse(key):
        b = (out/(panel+key+'.bin')).read_bytes()
        return wire.parse('JointBit',b,n)[0]
    data = {}
    for name in methods:
        first = parse(name+'2')
        for label in (['Swap'] if name=='Direct' else ['Swap','Reverse']):
            delta = (parse(name+'2'+label)!=first).sum(1)
            data[name+'2'+label] = float(delta.mean())
        if name=='Direct':
            continue
        second = parse(name+'4')
        data[name+'2'] = float((first!=parse(name+'1')).sum(1).mean())
        data[name+'4'] = float((second!=first).sum(1).mean())
        for label in ('Swap','Reverse'):
            data[name+'4'+label] = float((parse(name+'4'+label)!=second).sum(1).mean())
    return data
