"""Offline F642 diagnostic of saved CAPG files. No query or retrieval dependencies."""
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np


HEADER = struct.Struct("<4s5IQ")
U32 = struct.Struct("<I")
LINKS = tuple(struct.Struct("<"+"If"*d) for d in range(31))
VECTOR_BYTES = 768*4
LIMIT = 131072


def _check(ok, where):
    if not ok:
        raise ValueError(f"Invalid CAPG snapshot: {where}")


def _adjacency(path):
    """Stream past vectors, checking addresses at every level. Keep only base IDs."""
    with Path(path).open("rb",buffering=1<<20) as stream:
        def read(size):
            data = stream.read(size)
            _check(len(data)==size, "truncated file")
            return data

        magic,version,n,_,layers,entry,total = HEADER.unpack(read(HEADER.size))
        _check(magic==b"CAPG" and version==1 and 1<=n<=LIMIT and
               1<=layers<=5 and entry<n, "header")
        adjacency = np.full((n,30),-1,dtype=np.int32)
        heights = bytearray(n)
        needed = bytearray(n)
        seen = 0
        for i in range(n):
            h, = U32.unpack_from(read(VECTOR_BYTES+4),VECTOR_BYTES)
            _check(h<layers, (i,"height"))
            heights[i] = h
            for level in range(h+1):
                degree, = U32.unpack(read(4))
                _check(degree<=(16 if level else 30), (i,level,"degree"))
                record = LINKS[degree]
                edges = record.unpack(read(record.size))
                ids = edges[::2]
                _check(len(set(ids))==degree and i not in ids and max(ids,default=0)<n and
                       all(map(math.isfinite,edges[1::2])), (i,level,"link"))
                seen += degree
                if level:
                    for j in ids:
                        needed[j] = max(needed[j],level)
                else:
                    # The two implicit chain neighbors are never serialized.
                    _check(i-1 not in ids and i+1 not in ids, (i,"duplicate chain link"))
                    adjacency[i,:degree] = ids
        _check(seen==total and not stream.read(1), "edge count or trailing data")
        _check(max(heights)+1==layers and heights.index(layers-1)==entry, "entry or maximum level")
        _check(all(a<=b for a,b in zip(needed,heights)), "ineligible upper-level target")
    return adjacency


def _measure(path):
    adj = _adjacency(path)
    n = len(adj)
    counts = np.zeros((n,2),dtype=np.int64)
    mutual = np.zeros(n,dtype=np.int64)
    # Look for reverse arcs in at most 512 * 30 target lists at once.
    for start in range(0,n,512):
        block = adj[start:start+512]
        src,col = np.nonzero(block>=0)
        dst = block[src,col]
        counts[start:start+len(block),1] = np.bincount(src,minlength=len(block))
        np.add.at(counts[:,0],dst,1)
        reverse = (adj[dst]==(start+src[:,None])).any(axis=1)
        mutual[start:start+len(block)] = np.bincount(src[reverse],minlength=len(block))
    _check(counts[:,0].sum()==counts[:,1].sum() and mutual.sum()%2==0, "edge accounting")
    return counts,mutual


def _fraction(counts, mutual):
    arcs = int(counts[:,1].sum())
    return int(mutual.sum())/arcs if arcs else 0.0


def degrees(path):
    """Return integer [incoming, outgoing] counts and the fraction of arcs with a reverse.

    Rows are in insertion order. Each mutual pair contributes two directed arcs.
    For a graph with no semantic arcs the returned fraction is 0.0.
    """
    counts,mutual = _measure(path)
    return counts,_fraction(counts,mutual)


def group(counts, positions):
    """Summarize selected arrival indices. Repeated positions retain their weight."""
    pos = np.asarray(positions if isinstance(positions,np.ndarray) else list(positions))
    if pos.dtype==np.bool_ and pos.shape==(len(counts),):
        pos = np.flatnonzero(pos)
    if pos.ndim!=1 or (pos.size and (pos.dtype.kind not in "iu" or pos.min()<0 or pos.max()>=len(counts))):
        raise ValueError("Invalid insertion positions")
    if not pos.size:
        return dict(n=0,zero_in=0,mean_in=None,mean_out=None,p10_in=None,median_in=None)
    incoming,outgoing = counts[pos].T
    low,median = np.percentile(incoming,[10,50])
    return dict(n=len(pos), zero_in=int((incoming==0).sum()), mean_in=float(incoming.mean()),
                mean_out=float(outgoing.mean()), p10_in=float(low), median_in=float(median))


def summary(path):
    """Report whole-graph and insertion quartile statistics by source position."""
    counts,mutual = _measure(path)
    def describe(ids):
        return dict(**group(counts,ids),arcs=int(counts[ids,1].sum()),
                    reciprocal_fraction=_fraction(counts[ids],mutual[ids]))
    ids = np.arange(len(counts))
    return dict(**describe(ids),quartiles=[describe(part) for part in np.array_split(ids,4)])


if __name__=="__main__":
    if len(sys.argv)!=2:
        sys.exit("usage: python edge_geometry.py SNAPSHOT.bin")
    print(json.dumps(summary(sys.argv[1]),indent=2,allow_nan=False))
