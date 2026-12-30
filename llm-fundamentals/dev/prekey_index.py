"""F365. Store one 128-coordinate mean or its 384 signs. Query only visited leaves."""
import numpy as np

import suffix_probe
import storybank_index as tree


def pool(components):
    assert components.dtype == np.float16
    assert components.ndim == 3 and components.shape[1] in (4,6) and components.shape[2] == 128
    return components.mean(1,dtype='f8').astype('<f2')


def unit(values):
    x = values.astype('f8')
    norm = np.linalg.norm(x,axis=-1,keepdims=True)
    assert np.isfinite(norm).all() and norm.min() > 1.e-8
    return x/norm


def signs(values):
    assert values.ndim == 2 and values.shape[1] == 128
    projection = suffix_probe.projection()[:128].copy()
    return np.packbits(unit(values) @ projection.astype('f8') >= 0,axis=1)


def build(packet):
    if packet.dtype == np.uint8:
        return tree.build(packet,'Grouped')
    assert packet.dtype == np.float16 and packet.shape[1] == 128
    return tree.tree.construct(unit(packet),'Grouped')


def search(index,packet,query,width=16):
    if packet.dtype == np.uint8:
        return tree.search(index,packet,query,width)
    assert packet.dtype == query.dtype == np.float16
    q = unit(query)
    path,leaf = tree.tree.query(q,index,width)
    ranks = []
    for i in range(0,len(leaf),32):
        part = slice(i,i+32)
        ids = leaf[part]
        score = (unit(packet[ids])*q[part,None,:]).sum(-1)
        ranks.append(tree.top(score,ids))
    return path,leaf,np.vstack(ranks)


def scan(packet,query):
    if packet.dtype == np.uint8:
        return tree.exact(tree.directions(packet).astype('f4'),tree.directions(query).astype('f4'))
    return tree.exact(unit(packet),unit(query))


def multiple(banks,queries):
    assert queries.ndim == 2 and len(queries)%len(banks)==0
    answers = [search(index,packet,q) for (index,packet),q in
               zip(banks,np.split(queries,len(banks)),strict=True)]
    path,leaf,rank = [np.stack(a) for a in zip(*answers,strict=True)]
    return rank,dict(path=path,leaf=leaf)


def footprint(n,sign):
    h = tree.tree.height(n)
    width, per_leaf = (384,48) if sign else (128,256)
    leaves = n*per_leaf
    nodes = ((2<<h)-2)*width*2
    addresses = 4*n
    return dict(bytes_per_leaf=per_leaf,leaves=leaves,nodes=nodes,addresses=addresses,
                total=leaves+nodes+addresses,original_packed=112*n,original_uint16=128*n)
